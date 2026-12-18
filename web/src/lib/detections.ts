import type { Configuration, Metadata, Stage } from './schema.ts';
import { STAGES } from './schema.ts';
import * as v from 'valibot';
import { individualNameInput } from './individuals.ts';

/** How each outcome reads to the people reviewing recordings. */
export function stageLabel(stage: Stage): string {
	if (stage === 'approved') return 'Confirmed';
	return stage === 'rejected' ? 'False alarm' : 'Unreviewed';
}

/** A recording category as people read it: its folder name, capitalised. */
export function categoryName(type: string): string {
	return type.charAt(0).toUpperCase() + type.slice(1);
}

export function isArchiveSegment(value: string): boolean {
	return value.length > 0 && value !== '.' && value !== '..' && !/[/\\\0]/.test(value);
}

export const calendarDateInput = v.pipe(
	v.string(),
	v.isoDate(() => 'Enter a date in YYYY-MM-DD format.'),
	v.check(
		(value) => new Date(value).toJSON()?.slice(0, 10) === value,
		() => 'Enter a valid date.'
	)
);

export const recordingExportInput = v.pipe(
	v.object({
		type: v.optional(
			v.pipe(
				v.string(),
				v.check(isArchiveSegment, () => 'Invalid category.')
			)
		),
		stage: v.optional(v.picklist(STAGES)),
		individual: v.optional(individualNameInput),
		from: v.optional(calendarDateInput),
		to: v.optional(calendarDateInput),
		/** Only the picture without boxes and the event's details, to share for training a model. */
		content: v.optional(v.literal('photos'))
	}),
	v.check(
		({ from, to }) => !from || !to || from <= to,
		() => 'The end date must be on or after the start date.'
	)
);

export type RecordingExportFilter = v.InferOutput<typeof recordingExportInput>;

export const manualReviewSchema = v.object({
	validated: v.boolean(),
	source: v.picklist(['web', 'telegram']),
	reviewed_at: v.pipe(v.string(), v.isoTimestamp())
});
export type ManualReview = v.InferOutput<typeof manualReviewSchema>;

export function reviewedStage(archiveStage: Stage, review: ManualReview | null): Stage {
	return review ? (review.validated ? 'approved' : 'rejected') : archiveStage;
}

export const reviewDetectionInput = v.object({
	type: v.pipe(v.string(), v.check(isArchiveSegment)),
	archiveStage: v.picklist(STAGES),
	timestamp: v.pipe(v.string(), v.check(isArchiveSegment)),
	validated: v.nullable(v.boolean())
});

/** Color archived categories from their configured preset without storing extra metadata. */
export function recordingPresets({ config, app }: Configuration): Record<string, string> {
	const categories = new Map<string, Set<string>>();
	for (const [index, detector] of config.detectors.entries()) {
		for (const disk of detector.exporters?.disk ?? []) {
			if (!disk.directory) continue;
			const presets = categories.get(disk.directory) ?? new Set<string>();
			presets.add(app.detectors[index].preset ?? disk.directory);
			categories.set(disk.directory, presets);
		}
	}
	return Object.fromEntries(
		Array.from(categories, ([directory, presets]) => [
			directory,
			presets.size === 1 ? [...presets][0] : directory
		])
	);
}

/** Manual review overrides classification; media keeps its original archive location. */
export interface Detection extends Metadata {
	type: string;
	stage: Stage;
	archiveStage: Stage;
	review: ManualReview | null;
}

export interface DetectionPage {
	items: Detection[];
	hasMore: boolean;
	nextOffset: number;
	/** How many recordings could not be read. */
	warnings: number;
}

export const detectionFilterInput = v.object({
	type: v.optional(v.pipe(v.string(), v.check(isArchiveSegment))),
	stage: v.optional(v.picklist(STAGES)),
	individual: v.optional(individualNameInput),
	offset: v.pipe(v.number(), v.integer(), v.minValue(0)),
	limit: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100))
});

export type DetectionFilter = v.InferOutput<typeof detectionFilterInput>;

interface Verdict {
	/** Who decided: the validator, or a person here or in Telegram. */
	source: string;
	/** Why the AI check gave no answer. */
	failure?: string;
}

/** The outcome shown on a recording; unreviewed recordings have none. */
export function recordingVerdict(
	entry: Pick<Detection, 'stage' | 'review' | 'validation_error'>
): Verdict | null {
	if (!entry.review && entry.validation_error)
		return { source: 'Not checked', failure: entry.validation_error };
	if (entry.stage === 'unvalidated') return null;
	return {
		source: !entry.review
			? 'Checked by AI'
			: entry.review.source === 'telegram'
				? 'Reviewed in Telegram'
				: 'Reviewed by you'
	};
}

/** Where a recording is kept: its category, the stage folder and its timestamp. */
export type RecordingAddress = Pick<Detection, 'type' | 'archiveStage' | 'timestamp'>;

export function detectionKey(address: RecordingAddress): string {
	return JSON.stringify([address.type, address.archiveStage, address.timestamp]);
}

/** New recordings can shift offset pages; keep each archive entry once. */
export function mergeDetections(current: Detection[], incoming: Detection[]): Detection[] {
	return [
		...new Map([...current, ...incoming].map((entry) => [detectionKey(entry), entry])).values()
	];
}

/** Only count a recommendation made before a manual verdict, once per event. */
export function dinoComparison(entries: Pick<Detection, 'dino' | 'review' | 'event_id'>[]) {
	const seen = new Set<string>();
	const real = { flagged: 0, total: 0 };
	const falseAlarms = { flagged: 0, total: 0 };
	for (const { dino, review, event_id } of entries) {
		if (!dino || !review || dino.frames !== 3 || !event_id || seen.has(event_id)) continue;
		seen.add(event_id);
		const group = review.validated ? real : falseAlarms;
		group.total++;
		if (dino.decision === 'likely_false') group.flagged++;
	}
	return { real, falseAlarms };
}

export function dinoAdvice(dino: NonNullable<Detection['dino']>): string {
	if (dino.filtered) return 'Filtered by DINO';
	if (dino.decision === 'learning') return 'More reviews needed';
	if (dino.decision === 'unavailable') return 'Check unavailable';
	if (dino.decision === 'likely_false') return 'Likely false alarm';
	if (dino.decision === 'likely_real') return 'Likely real event';
	return 'Inconclusive';
}
