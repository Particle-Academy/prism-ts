import { createServer } from 'node:http';
import type { IncomingMessage, RequestListener, Server, ServerResponse } from 'node:http';
import { createServer as createSecureServer } from 'node:https';
import type { Server as SecureServer } from 'node:https';
import * as net from 'node:net';
import type { Socket } from 'node:net';
import * as tls from 'node:tls';
import { certificateFor } from './certificate.js';

/**
 * Two servers on this machine that stand for every host there is: each
 * connection a test opens is noted with the address it was opened to, and then
 * led to one of them. Nothing leaves the machine, and what was noted is what
 * really got a connection, whatever the code under test says.
 */
export interface Contact {
  /** What the connection was opened to: an address, or a name if one was given. */
  host: string;
  port: number;
}

export interface Arrival {
  secure: boolean;
  url: string;
  headers: IncomingMessage['headers'];
  /** The name the client asked the TLS server for; false when it asked for none. */
  servername: string | false | null;
}

/** What an address does with a connection. The default is to accept it; `raw` hands the bare connection to `serve`. */
export type Behaviour = 'accepts' | 'refuses' | 'silent' | 'raw';

export class LocalInternet {
  readonly contacts: Contact[] = [];
  readonly arrivals: Arrival[] = [];
  /** The client's end of every contact. */
  readonly sockets: Socket[] = [];
  /** How many connections are open now. */
  open = 0;
  behaviour: (address: string) => Behaviour = () => 'accepts';
  respond: (request: IncomingMessage, response: ServerResponse, at: number) => void = (_request, response) => { response.end('image'); };

  /** What a `raw` address does with each request that has come. The default is nothing at all. */
  serve: (socket: Socket, request: string, at: number) => void = () => undefined;

  #plain!: Server;
  #secure!: SecureServer;
  #raw!: net.Server;
  #restore: () => void = () => undefined;

  static async start(): Promise<LocalInternet> {
    const one = new LocalInternet();
    await one.#start();

    return one;
  }

  /** Give the TLS server a certificate for these, which the client trusts. */
  certify(names: readonly string[], addresses: readonly string[] = [], trusted = true): void {
    const made = certificateFor(names, addresses);
    this.#secure.setSecureContext(made);
    tls.setDefaultCACertificates(trusted ? [made.cert] : []);
  }

  forget(): void {
    this.contacts.length = 0;
    this.arrivals.length = 0;
    this.sockets.length = 0;
    this.behaviour = () => 'accepts';
    this.serve = () => undefined;
    this.respond = (_request, response) => { response.end('image'); };
  }

  async stop(): Promise<void> {
    this.#restore();
    for (const server of [this.#plain, this.#secure]) server.closeAllConnections();
    for (const socket of this.sockets) socket.destroy();
    for (const server of [this.#plain, this.#secure, this.#raw]) await new Promise((resolve) => server.close(resolve));
  }

  async #start(): Promise<void> {
    const listener = (secure: boolean): RequestListener => (request, response) => {
      const socket = request.socket as Socket & { servername?: string | false };
      this.arrivals.push({ secure, url: request.url ?? '', headers: request.headers, servername: secure ? socket.servername ?? null : null });
      // Without it, `fetch` keeps its connection open for the next request.
      response.setHeader('connection', 'close');
      this.respond(request, response, this.arrivals.length - 1);
    };
    this.#plain = createServer(listener(false));
    this.#secure = createSecureServer(certificateFor(['none.test']), listener(true));
    let requests = 0;
    this.#raw = net.createServer((socket) => {
      let request = '';
      socket.on('data', (data) => {
        request += data.toString('latin1');
        for (let end = request.indexOf('\r\n\r\n'); end !== -1; end = request.indexOf('\r\n\r\n')) {
          const one = request.slice(0, end + 4);
          request = request.slice(end + 4);
          this.serve(socket, one, requests++);
        }
      });
    });
    for (const server of [this.#plain, this.#secure, this.#raw]) {
      server.on('connection', (socket: Socket) => {
        this.open += 1;
        socket.once('close', () => { this.open -= 1; });
        socket.on('error', () => undefined);
      });
      await new Promise<void>((resolve) => { server.listen(0, '127.0.0.1', resolve); });
    }

    const authorities = tls.getCACertificates('default');
    const prototype = net.Socket.prototype as unknown as { connect: (this: Socket, ...args: unknown[]) => Socket };
    const connect = prototype.connect;
    const here = (server: net.Server): number => (server.address() as net.AddressInfo).port;
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const internet = this;
    prototype.connect = function (this: Socket, ...args: unknown[]): Socket {
      const given = (Array.isArray(args[0]) ? (args[0] as unknown[])[0] : args[0]) as { host?: string; port?: number; lookup?: unknown } | number;
      if (typeof given !== 'object') return connect.apply(this, args);
      const host = given.host ?? '';
      internet.contacts.push({ host, port: Number(given.port) });
      internet.sockets.push(this);
      const does = internet.behaviour(host);
      if (does === 'silent') {
        Object.assign(this, { connecting: true });

        return this;
      }
      if (does === 'refuses') {
        // As Node ends a refused connection. A free port would not do: a connection to it can meet itself.
        Object.assign(this, { connecting: true });
        setImmediate(() => { this.destroy(Object.assign(new Error('connect ECONNREFUSED'), { code: 'ECONNREFUSED', syscall: 'connect' })); });

        return this;
      }
      const port = does === 'raw' ? here(internet.#raw) : here(this instanceof tls.TLSSocket ? internet.#secure : internet.#plain);
      const led = { ...given, host: '127.0.0.1', port };
      if (Array.isArray(args[0])) (args[0] as unknown[])[0] = led;
      else args[0] = led;

      return connect.apply(this, args);
    };
    this.#restore = () => {
      prototype.connect = connect;
      tls.setDefaultCACertificates(authorities);
    };
  }
}
