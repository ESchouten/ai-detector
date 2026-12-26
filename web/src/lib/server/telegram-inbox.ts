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
		for (const update of await getTelegramUpdates(token, this.offsets.get(token), signal)) {
			await this.onUpdate?.(token, update, signal);
			await consume?.(update);
			// After a week without updates Telegram goes on from any number, also a lower one.
			this.offsets.set(token, update.update_id + 1);
		}
	}
}
