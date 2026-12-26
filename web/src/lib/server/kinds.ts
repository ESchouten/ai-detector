import type { Kinds, KindWords } from '../kinds.ts';
import { currentLanguage } from './request-language.ts';

interface Words extends KindWords {
	/** The detector presets that setup offers, by ID, each with what it is to detect. */
	tasks: Record<string, string>;
}

/** A kind as its file in `config/kind/` holds it. */
export interface KindPreset {
	id: string;
	name: string;
	/** The detector presets that are about them, by ID, each with the facts that its alerts tell. */
	presets: Record<string, string[]>;
	/** Per language; one that is not here gets the English ones. */
	words: { en: Words; [language: string]: Words };
}

let presets: KindPreset[] = [];

/** The kinds as their files are now. */
export function rememberKinds(kinds: KindPreset[]): void {
	presets = kinds;
}

const wordsNow = ({ words }: KindPreset): Words => words[currentLanguage()] ?? words.en;

/** What the kinds are called, by their IDs, in the language to write in now. */
export function knownKinds(): Kinds {
	return Object.fromEntries(
		presets.map((kind) => {
			const { one, many, classes } = wordsNow(kind);
			return [kind.id, { one, many, classes: { ...kind.words.en.classes, ...classes } }];
		})
	);
}

/** The detector presets that setup offers for the kinds together, each with what it detects. */
export function knownTasks(): { preset: string; name: string }[] {
	return presets.flatMap((kind) =>
		Object.entries({ ...kind.words.en.tasks, ...wordsNow(kind).tasks }).map(([preset, name]) => ({
			preset,
			name
		}))
	);
}

/**
 * The kind that a detector preset is about, also in one of its modes, and what its alerts tell of
 * one that is recognised; nothing for a general preset.
 */
export function aboutPreset(preset: string): { kind: string; facts: string[] } | undefined {
	for (const { id: kind, presets: own } of presets)
		for (const [id, facts] of Object.entries(own))
			if (preset === id || preset.startsWith(`${id}.`)) return { kind, facts };
}
