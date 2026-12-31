import type { DetectorConfig } from './schema.ts';

/** Google's models with a free limit of their own, best first. */
export const GEMINI_MODELS: [string, ...string[]] = [
	'gemini/gemini-decision-2',
	'gemini/gemini-helium',
	'gemini/gemini-4-hydrogen',
	'gemini/gemini-3.8-flash',
	'gemini/gemini-3.6-flash',
	'gemini/gemini-3.5-flash-lite',
	'gemini/gemini-3.1-flash-lite'
];
export const AI_STUDIO_KEYS = 'https://aistudio.google.com/apikey';

/** Whether anything asks AI about what the detector sees; its question waits otherwise. */
export function checked(detector: DetectorConfig): boolean {
	return detector.vlm.some(({ connection }) => connection);
}

/**
 * The detector's first question about the same classes asked through this connection; the ones
 * after it keep theirs.
 */
export function askThrough(detector: DetectorConfig, connection: string): DetectorConfig {
	const asked = new Set<string>();
	const vlm = detector.vlm.map((question) => {
		const about = String(question.classes ?? []);
		if (asked.has(about)) return question;
		asked.add(about);
		return { ...question, connection };
	});
	return { ...detector, vlm };
}

/** The detector with none of its questions asked; they stay for when the check is turned on. */
export function withoutCheck(detector: DetectorConfig): DetectorConfig {
	return {
		...detector,
		vlm: detector.vlm.map((question) => ({ ...question, connection: undefined }))
	};
}
