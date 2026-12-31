import timers from 'node:timers/promises';
import type { Contract, KnownIndividual } from '../../generated/contract.ts';
import type { Config } from '../../schema.ts';
import { currentLanguage, installationLanguage, runInLanguage } from '../request-language.ts';
import { connected } from './index.ts';
import { Unanswered } from './provider.ts';

/** How long to wait after no answer, in milliseconds. A wrong token stays wrong for longer. */
const RETRY = { unreachable: 5000, token: 60_000 };
/** How often a system is asked who there are. */
const KNOWN_FOR = 10 * 60_000;

/**
 * Follow the systems that are connected while a detector runs, until the signal: tell it what
 * happens at their places and whom they know, after `meet` took those in. `log` hears when one stops
 * answering and when it answers.
 */
export function followProviders(
	config: Pick<Config, 'providers'>,
	tell: (command: Contract['happened' | 'known']) => void,
	log: (message: string) => void,
	signal: AbortSignal,
	meet: (kind: string, individuals: KnownIndividual[]) => Promise<void> = async () => {}
): void {
	for (const [id, provider] of connected(config)) {
		const { name, kind } = provider;
		const from = { provider: id, kind };
		// Nobody is known before the first answer, and then a read is nobody's name.
		tell({ type: 'known', ...from, individuals: [] });
		void repeat(name, 'who is at which place', async () => {
			const events = await provider.happened(signal);
			if (events.length) tell({ type: 'happened', ...from, events });
			return 0;
		});
		void repeat(name, 'who there are', async () => {
			// Whoever started monitoring may read another language than the messages are in.
			const language = installationLanguage() ?? currentLanguage();
			const individuals = await runInLanguage({ language }, () => provider.individuals(signal));
			// Their names go on without it, such as when the disk is full.
			await meet(kind, individuals).catch(() =>
				log(/* @wc-ignore */ `Cannot keep who has another number in ${name}`)
			);
			tell({ type: 'known', ...from, individuals });
			return KNOWN_FOR;
		});
	}

	/** Ask time and again; `ask` returns after how many milliseconds it wants to be asked again. */
	async function repeat(name: string, what: string, ask: () => Promise<number>): Promise<void> {
		let said: string | undefined;
		while (!signal.aborted) {
			let wait: number;
			try {
				wait = await ask();
				note(/* @wc-ignore */ `${name} says ${what}`);
			} catch (error) {
				if (signal.aborted) return;
				const { message, problem } =
					error instanceof Unanswered ? error : new Unanswered('unexpected error');
				note(/* @wc-ignore */ `${name} does not say ${what} (${message})`);
				wait = RETRY[problem];
			}
			await timers.setTimeout(wait, undefined, { signal }).catch(() => undefined);
		}

		/** Each answer after the last is of the same kind, until one is not. */
		function note(message: string): void {
			if (message !== said) log(message);
			said = message;
		}
	}
}
