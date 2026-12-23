import type { Contract } from '../generated/contract.ts';
import { wordsFor } from '../kinds.ts';
import type { Config } from '../schema.ts';
import { knownKinds } from './kinds.ts';
import { currentLanguage, runInLanguage } from './request-language.ts';

/** What the detector's messages to people say, in the language of these settings. */
export function messageWords({ language, individuals }: Config): Contract['words'] {
	return runInLanguage({ language: language ?? currentLanguage() }, () => ({
		type: 'words',
		question: 'Is this detection correct?',
		individuals: Object.fromEntries(
			Object.keys(individuals).map((kind) => [kind, wordsFor(knownKinds(), kind).called('{name}')])
		)
	}));
}
