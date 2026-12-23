import type { Kind, Kinds } from '../kinds.ts';
import type { Locale } from '../locales.ts';
import { currentLanguage } from './request-language.ts';

/** Something the setup offers to do on a camera, as a preset sets it. */
export interface Task {
	name: string;
	/** What it looks for, in one line. */
	about: string;
	/** The ID of a detector preset, or of an identity preset when it is to recognise them. */
	preset: string;
	identity?: boolean;
}

/** A kind as its file in `config/kind/` holds it, in English. */
export interface KindPreset extends Kind {
	id: string;
	name: string;
	/** The detector presets that are about them, by ID. */
	presets: string[];
	tasks: Task[];
	/** Its texts in other languages, by the English one. */
	translations: Partial<Record<Locale, Record<string, string>>>;
}

let presets: KindPreset[] = [];

/** The kinds as their files are now. */
export function rememberKinds(kinds: KindPreset[]): void {
	presets = kinds;
}

/** A text of a kind in the language to write in now, or in English while it has no translation. */
const say = ({ translations }: KindPreset, text: string): string =>
	translations[currentLanguage()]?.[text] ?? text;

const sayAll = <T extends object>(kind: KindPreset, texts: T): T =>
	Object.fromEntries(Object.entries(texts).map(([key, text]) => [key, say(kind, text)])) as T;

/** What the application knows of the kinds of individuals, by their IDs. */
export function knownKinds(): Kinds {
	return Object.fromEntries(
		presets.map((kind) => [
			kind.id,
			{
				words: sayAll(kind, kind.words),
				facts: kind.facts.map((fact) => ({
					...fact,
					name: say(kind, fact.name),
					...(fact.type === 'choice' && { choices: sayAll(kind, fact.choices) })
				}))
			}
		])
	);
}

/** What the setup offers for the kinds together. */
export function knownTasks(): Task[] {
	return presets.flatMap((kind) =>
		kind.tasks.map((task) => ({
			...task,
			name: say(kind, task.name),
			about: say(kind, task.about)
		}))
	);
}

/** The kind that a detector preset is about, also in one of its modes; none for a general one. */
export function kindOfPreset(preset: string): string | undefined {
	return presets.find((kind) =>
		kind.presets.some((id) => preset === id || preset.startsWith(`${id}.`))
	)?.id;
}
