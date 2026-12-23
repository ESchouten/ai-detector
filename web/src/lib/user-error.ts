import { isValiError } from 'valibot';

/** An error in words for the person who uses the application, who is shown them as they are. */
export class UserError extends Error {
	/** A page that helps further. */
	readonly helpUrl?: string;

	constructor(message: string, { helpUrl, ...options }: ErrorOptions & { helpUrl?: string } = {}) {
		super(message, options);
		this.helpUrl = helpUrl;
	}
}

/** What an error says to the person, when it was written for them or is about what they filled in. */
export function wordsOf(error: unknown): string | undefined {
	return error instanceof UserError || isValiError(error) ? error.message : undefined;
}
