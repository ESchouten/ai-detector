import { readableName } from './format.ts';
import { language } from './locales.ts';

/** What the individuals of a kind are called within a sentence, in one language. */
export interface KindWords {
	/** One of them, such as cow. */
	one: string;
	/** Several of them, such as cows. */
	many: string;
	/** The classes of a model that say something about them, such as a raised tail. */
	classes?: Record<string, string>;
}

/** Kinds by their IDs in the settings. One that is not here is followed all the same. */
export type Kinds = Record<string, KindWords | undefined>;

const capital = (text: string) => text.charAt(0).toLocaleUpperCase(language()) + text.slice(1);

/**
 * The sentences that say which kind they are about. A kind only has its word in the form that a
 * dictionary has, so a translation gives that word a place where its language needs no other.
 */
export function wordsFor(kinds: Kinds = {}, id?: string) {
	const { one, many, classes }: KindWords = (id && kinds[id]) || {
		one: '',
		many: /* @wc-include */ 'identities'
	};
	const called = (word: string, name: string) => (word ? `${word} ${name}` : name);
	return {
		/** All of them, as their page is called. */
		title: capital(many),
		/** What naming them is for. */
		about: `Give a name or number in the live picture or on a recording. Alerts and recordings then say who it is, such as ${called(one, '412')}.`,
		/** What to do to recognise them. */
		turnOn: capital(`Recognise ${many}`),
		/** Those that have a name. */
		named: capital(`${many} with a name`),
		/** Asks whether one is this one. */
		isIt: (name: string) => `Is this ${called(one, name)}?`,
		/** One in full, where it is not clear yet what it is. */
		called: (name: string) => called(capital(one), name),
		/** What a detector can look for. */
		ofClass: (name: string) => classes?.[name] ?? readableName(name)
	};
}

/** The sentences for these kinds together: about its own word when it is only one. */
export const wordsForAll = (kinds: Kinds | undefined, together: { id: string }[]) =>
	wordsFor(kinds, together.length === 1 ? together[0].id : undefined);
