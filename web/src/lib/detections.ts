import type { DinoReview, EventMetadata, ManualReview } from './generated/contract.ts';
import type { Config, Stage } from './schema.ts';
import { STAGES } from './schema.ts';
import * as v from 'valibot';
import { individualNameInput, kindInput } from './individuals.ts';

/** How each outcome reads to the people reviewing recordings. */
export function stageLabel(stage: Stage): string {
	if (stage === 'approved') return 'Confirmed';
	return stage === 'rejected' ? 'False alarm' : 'Unreviewed';
}

/** What a recording category is called, and what its colour comes from. */
export interface Category {
	name: string;
	seed: string;
}

/** The categories that detectors record in, by the names of their folders. */
export type Categories = Record<string, Category | undefined>;

/** A category as people read it. One that nothing records in now has its folder's name. */
export const categoryOf = (categories: Categories, type: string): Category =>
	categories[type] ?? { name: type.charAt(0).toUpperCase() + type.slice(1), seed: type };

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
		kind: v.optional(kindInput),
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

export function reviewedStage(archiveStage: Stage, review: ManualReview | null): Stage {
	return review ? (review.validated ? 'approved' : 'rejected') : archiveStage;
}

export const reviewDetectionInput = v.object({
	type: v.pipe(v.string(), v.check(isArchiveSegment)),
	archiveStage: v.picklist(STAGES),
	timestamp: v.pipe(v.string(), v.check(isArchiveSegment)),
	validated: v.nullable(v.boolean())
});

/**
 * A category is called as the detector that records in it and has the colour of its preset, as long
 * as no other name or preset shares the folder.
 */
export function recordingCategories({ detectors }: Config): Categories {
	const recording = new Map<string, { names: Set<string>; seeds: Set<string> }>();
	for (const { name, exporters, preset } of Object.values(detectors)) {
		for (const { directory } of exporters.disk) {
			if (!directory) continue;
			const { names, seeds } = recording.get(directory) ?? { names: new Set(), seeds: new Set() };
			recording.set(directory, {
				names: names.add(name || directory),
				seeds: seeds.add(preset?.id ?? directory)
			});
		}
	}
	return Object.fromEntries(
		Array.from(recording, ([directory, { names, seeds }]) => {
			const folder = categoryOf({}, directory);
			return [
				directory,
				{
					name: names.size === 1 ? [...names][0] : folder.name,
					seed: seeds.size === 1 ? [...seeds][0] : folder.seed
				}
			];
		})
	);
}

/** Manual review overrides classification; media keeps its original archive location. */
export interface Detection extends EventMetadata {
	type: string;
	stage: Stage;
	archiveStage: Stage;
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
	kind: v.optional(kindInput),
	offset: v.pipe(v.number(), v.integer(), v.minValue(0)),
	limit: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100))
});

export type DetectionFilter = v.InferOutput<typeof detectionFilterInput>;

interface Verdict {
	/** The original automatic rejection, when a person subsequently confirmed it. */
	original?: string;
	/** Who decided: the validator, or a person here or in Telegram. */
	source: string;
	/** Why the AI check gave no answer. */
	failure?: string;
}

type VerdictInput = Pick<
	Detection,
	'stage' | 'review' | 'validation_error' | 'validated' | 'archiveStage'
> & { dino: Pick<DinoReview, 'filtered'> | null };

function rejectionSource(entry: VerdictInput): string | undefined {
	if (entry.stage !== 'rejected' || entry.archiveStage !== 'rejected' || entry.validated !== false)
		return;
	if (entry.dino?.filtered) return 'Rejected by DINOv2';
	return 'Rejected by VLM';
}

/** Only the false alarm view distinguishes the local check from later verification. */
export function recordingVerdict(entry: VerdictInput, showRejectionSource = false): Verdict | null {
	if (!entry.review && entry.validation_error)
		return { source: 'Not checked', failure: entry.validation_error };
	if (entry.stage === 'unvalidated') return null;
	const original = showRejectionSource ? rejectionSource(entry) : undefined;
	if (!entry.review) return { source: original ?? 'Checked by AI' };
	return {
		source: entry.review.source === 'telegram' ? 'Reviewed in Telegram' : 'Reviewed by you',
		...(original && { original })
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
