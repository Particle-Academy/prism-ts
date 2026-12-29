import { UNUSABLE_ARGUMENTS, type ToolCallArguments } from '../value-objects/tool-call.js';

/**
 * Whether a reply that is over gives no reason for stopping: the field is
 * missing, null or an empty text. Nothing then says that it was cut off, so it
 * counts as complete here. A reason that is given but not known, or that is no
 * text, may say so.
 */
export function givesNoReason(reason: unknown): boolean {
  return reason === undefined || reason === null || reason === '';
}

/**
 * The arguments of a reply's calls, once the reply is over. A reply cut off
 * before its last call's arguments arrived leaves them empty, which reads like
 * a call that takes none. So when the reply gives a reason that does not say it
 * is complete, empty arguments of its last call are unusable, whatever follows
 * it: never `{}`, input the model never gave. An earlier call is taken as
 * finished. Text the model wrote is left as it is: `{}` as text is no
 * arguments, half an object is malformed already.
 */
export function argumentsReceived(args: ToolCallArguments, isLastCall: boolean, complete: boolean): ToolCallArguments {
  const empty = typeof args === 'string' ? args === '' : Object.keys(args).length === 0;

  return isLastCall && !complete && empty ? UNUSABLE_ARGUMENTS : args;
}
