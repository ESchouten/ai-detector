import { getTelegramUpdates, type TelegramUpdate } from './telegram.ts';

type ReceiveUpdate = (token: string, update: TelegramUpdate, signal?: AbortSignal) => Promise<void>;

/** Pairing and background reviews share offsets; TelegramPairings owns exclusive polling. */
export class TelegramInbox {
	private offsets = new Map<string, number>();
	private onUpdate?: ReceiveUpdate;

	constructor(onUpdate?: ReceiveUpdate) {
		this.onUpdate = onUpdate;
	}

	async receive(
		token: string,
		signal?: AbortSignal,
		consume?: (update: TelegramUpdate) => Promise<void>
	): Promise<void> {
		let offset = this.offsets.get(token);
		for (const update of await getTelegramUpdates(token, offset, signal)) {
			if (offset !== undefined && update.update_id < offset) continue;
			await this.onUpdate?.(token, update, signal);
			await consume?.(update);
			offset = update.update_id + 1;
			this.offsets.set(token, offset);
		}
	}
}
