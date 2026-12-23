import * as cow from './cow.ts';
import type { Kind, Words } from './kind.ts';

/**
 * What the application knows of the kinds of individuals, by their IDs in the settings. Every kind
 * can be followed; one that is not here only has nothing of its own.
 */
export const KINDS: Record<string, Kind | undefined> = { cow };

/** The words for a kind, or those that fit any. */
export function wordsFor(kind?: string): Words {
	return (
		(kind && KINDS[kind]?.words()) || {
			title: 'Identities',
			about:
				'Give an individual a name or number in the live picture or on a recording. Alerts and recordings then say who it is.',
			turnOn: 'Turn on identities',
			tap: 'Tap one in the picture to say who it is. It can be named a few seconds after it appears.',
			named: 'Named identities',
			noneNamed: 'No identities named yet.',
			who: 'Who is this?',
			isIt: (name) => `Is this ${name}?`,
			called: (name) => name
		}
	);
}

/** The words for these kinds together: its own when it is only one. */
export function wordsForAll(kinds: { id: string }[]): Words {
	return wordsFor(kinds.length === 1 ? kinds[0].id : undefined);
}

/** The kind that a detector preset is about, also in one of its modes; none for a general one. */
export function kindOfPreset(preset: string): string | undefined {
	return Object.keys(KINDS).find((kind) =>
		KINDS[kind]?.presets.some((id) => preset === id || preset.startsWith(`${id}.`))
	);
}
