import type { Message } from '../../src/index.js';

let steps: number | null = null;
let characters = 0;
const add = (n: number): void => { if (steps !== null) steps += n; };

type Method = (this: unknown, ...args: unknown[]) => unknown;

/** Puts `made` in place of a method until the returned function is called. */
function replace(owner: object, name: string, made: (own: Method) => Method): () => void {
  const before = Object.getOwnPropertyDescriptor(owner, name)!;
  Object.defineProperty(owner, name, { ...before, value: made(before.value as Method) });

  return () => { Object.defineProperty(owner, name, before); };
}

export interface Counted { steps: number; characters: number }

/**
 * The steps `work` takes: every call of a function handed to a list method,
 * every entry a built-in method walks or copies, every use of a map or a set,
 * and every look at the kind of a message made with watched(). The characters
 * JSON reads or writes are counted apart: they are many, and would hide a
 * small number of steps that grows with the square. A plain loop over anything
 * else is not seen.
 */
export async function countSteps(work: () => void | Promise<void>): Promise<Counted> {
  const eachEntry = (own: Method): Method => function counted(first, ...rest) {
    if (typeof first !== 'function') return own.call(this, first, ...rest);

    return own.call(this, function each(this: unknown, ...args: unknown[]) { add(1); return (first as Method).apply(this, args); }, ...rest);
  };
  const wholeList = (own: Method): Method => function counted(...args) { add((this as unknown[]).length + 1); return own.apply(this, args); };
  const one = (own: Method): Method => function counted(...args) { add(1); return own.apply(this, args); };
  const listed = (own: Method): Method => function counted(...args) { const made = own.apply(this, args); add((made as unknown[]).length + 1); return made; };
  const undo = [
    ...['some', 'find', 'findIndex', 'filter', 'every', 'map', 'flatMap', 'forEach', 'reduce'].map((name) => replace(Array.prototype, name, eachEntry)),
    ...['includes', 'indexOf', 'slice', 'concat', 'join', 'sort', 'reverse', 'shift', 'unshift', 'splice'].map((name) => replace(Array.prototype, name, wholeList)),
    ...['keys', 'entries', 'values'].map((name) => replace(Object, name, listed)),
    replace(JSON, 'parse', (own) => function counted(...args) { characters += String(args[0]).length + 1; return own.apply(this, args); }),
    replace(JSON, 'stringify', (own) => function counted(...args) { const made = own.apply(this, args); characters += String(made).length + 1; return made; }),
    ...['get', 'set', 'has'].map((name) => replace(Map.prototype, name, one)),
    ...['add', 'has'].map((name) => replace(Set.prototype, name, one)),
  ];
  steps = 0;
  characters = 0;
  try {
    await work();

    return { steps, characters };
  } finally {
    steps = null;
    for (const back of undo) back();
  }
}

/** The message, each look at its kind counted as a step. */
export function watched<T extends Message>(message: T): T {
  const kind = message.type;

  return Object.defineProperty(message, 'type', { enumerable: true, configurable: true, get() { add(1); return kind; } });
}
