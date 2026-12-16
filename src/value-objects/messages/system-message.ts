import type { JsonObject } from '../../json.js';
import { MessageOptions } from './message-options.js';

export class SystemMessage extends MessageOptions {
  readonly type = 'system' as const;

  constructor(readonly content: string) {
    super();
  }

  protected copy(): this {
    return new SystemMessage(this.content) as this;
  }

  toObject(): JsonObject {
    return {
      type: 'system',
      content: this.content,
    };
  }

  static fromObject(object: JsonObject): SystemMessage {
    return new SystemMessage(typeof object.content === 'string' ? object.content : '');
  }
}
