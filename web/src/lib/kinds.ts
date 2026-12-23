import type { Fact } from './facts.ts';

/** How the application speaks of the individuals of a kind. */
interface Texts {
	/** All of them, as their page is called. */
	title: string;
	/** What naming them is for. */
	about: string;
	/** What to do to recognise them. */
	turnOn: string;
	/** Above the live picture in which they can be named. */
	tap: string;
	/** Those that have a name. */
	named: string;
	/** That there are none yet. */
	noneNamed: string;
	/** Asks who one is. */
	who: string;
}

/** What the application knows of a kind of individual, in one language. */
export interface Kind {
	/** Two of these have a place for the name, written as `{name}`. */
	words: Texts & {
		/** Asks whether one is this one. */
		isIt: string;
		/** One in full, where it is not clear yet what it is. */
		called: string;
	};
	/** What can be known of one. */
	facts: Fact[];
}

/** Kinds by their IDs in the settings. One that is not here is followed all the same. */
export type Kinds = Record<string, Kind | undefined>;

interface Words extends Texts {
	isIt(name: string): string;
	called(name: string): string;
}

/** The words for a kind, or those that fit any. */
export function wordsFor(kinds: Kinds = {}, id?: string): Words {
	const words = id && kinds[id]?.words;
	if (words)
		return {
			...words,
			isIt: (name) => words.isIt.replace('{name}', () => name),
			called: (name) => words.called.replace('{name}', () => name)
		};
	return {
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
	};
}

/** The words for these kinds together: its own when it is only one. */
export function wordsForAll(kinds: Kinds | undefined, together: { id: string }[]): Words {
	return wordsFor(kinds, together.length === 1 ? together[0].id : undefined);
}
