import { errorMessage } from '../remote-calls.ts';

/** What a person has a page do, such as save: whether that is under way, and why it failed. */
export class Attempt {
	pending = $state(false);
	error = $state('');

	/** `failed` says what went wrong when nothing better is known. */
	async run(action: () => Promise<unknown>, failed: string): Promise<void> {
		this.pending = true;
		this.error = '';
		try {
			await action();
		} catch (cause) {
			this.error = errorMessage(cause, failed);
		} finally {
			this.pending = false;
		}
	}
}
