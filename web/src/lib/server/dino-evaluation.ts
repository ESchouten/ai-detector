import type { Metadata } from '../schema.ts';

type Check = NonNullable<Metadata['dino']>;
type Group = {
	camera: string | null;
	label: string | null;
	source: NonNullable<Check['source']> | null;
	rule: Check['rule'];
};

type Outcome = {
	group: string;
	action: 'filtered' | 'passed';
	review: 'approved' | 'rejected' | 'unreviewed';
	decision: Check['decision'];
	three_frames: boolean;
};

function counts() {
	return {
		events: 0,
		three_frames: 0,
		decisions: { learning: 0, unavailable: 0, uncertain: 0, likely_real: 0, likely_false: 0 },
		filtered: { approved: 0, rejected: 0, unreviewed: 0 },
		passed: { approved: 0, rejected: 0, unreviewed: 0 }
	};
}

function add(target: ReturnType<typeof counts>, event: Outcome) {
	target.events++;
	if (event.three_frames) target.three_frames++;
	target.decisions[event.decision]++;
	target[event.action][event.review]++;
}

function grouping(camera: Metadata['camera'], dino: Check): Group {
	const rule = dino.rule;
	return {
		camera: camera ?? null,
		label: dino.label ?? null,
		source: dino.source ?? null,
		rule: rule
			? {
					model_key: rule.model_key,
					mode: rule.mode,
					confidence: rule.confidence,
					examples_min: rule.examples_min,
					similarity_min: rule.similarity_min,
					margin_min: rule.margin_min
				}
			: null
	};
}

/** Count an event once across disk destinations. Keep no media, names or individual scores. */
export class DinoEvaluation {
	private groups = new Map<string, Group>();
	private events = new Map<string, Outcome | null>();
	private recordings = 0;
	private missingId = 0;
	private invalidMetadata = 0;

	record(metadata: Metadata | undefined) {
		this.recordings++;
		if (metadata?.dino?.filtered === undefined) {
			this.invalidMetadata++;
			return;
		}
		const { event_id, camera, review, dino } = metadata;
		if (!event_id) {
			this.missingId++;
			return;
		}
		const group = grouping(camera, dino);
		const key = JSON.stringify(group);
		this.groups.set(key, group);
		const outcome: Outcome = {
			group: key,
			action: dino.filtered ? 'filtered' : 'passed',
			review: review ? (review.validated ? 'approved' : 'rejected') : 'unreviewed',
			decision: dino.decision,
			three_frames: (dino.frames ?? 0) >= 3
		};
		const previous = this.events.get(event_id);
		if (previous === undefined) this.events.set(event_id, outcome);
		else if (previous && JSON.stringify(previous) !== JSON.stringify(outcome)) {
			this.events.set(event_id, null);
		}
	}

	report() {
		const total = counts();
		const results = new Map<string, Group & ReturnType<typeof counts>>();
		let conflicts = 0;
		for (const event of this.events.values()) {
			if (event === null) {
				conflicts++;
				continue;
			}
			const group = results.get(event.group) ?? { ...this.groups.get(event.group)!, ...counts() };
			add(group, event);
			add(total, event);
			results.set(event.group, group);
		}
		return {
			version: 1,
			recordings: this.recordings,
			invalid_metadata: this.invalidMetadata,
			missing_event_id: this.missingId,
			duplicate_copies: this.recordings - this.invalidMetadata - this.missingId - this.events.size,
			conflicting_events: conflicts,
			total,
			groups: Array.from(results.values())
		};
	}
}
