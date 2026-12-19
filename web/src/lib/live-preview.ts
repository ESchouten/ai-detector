import * as v from 'valibot';

const coordinate = v.pipe(v.number(), v.finite());
/** Who a tracked box is, once the detector saved its pictures as a sighting. */
const identitySchema = v.object({
	sighting: v.pipe(v.string(), v.regex(/^[a-f0-9]{32}$/)),
	/** Set when the detector recognises it, or it was given a name: by a person, an identity provider or a reader of the name it carries. */
	name: v.nullable(v.string()),
	/** The named identities it resembles most, best first. */
	candidates: v.array(v.object({ name: v.string(), score: coordinate }))
});
export type Identity = v.InferOutput<typeof identitySchema>;
/** The boxes of one analyzed picture, with coordinates in pixels of the given image size. */
export const frameSchema = v.object({
	version: v.literal(1),
	runId: v.string(),
	sourceKey: v.string(),
	ruleId: v.string(),
	publishedAt: v.pipe(v.string(), v.isoTimestamp()),
	image: v.object({
		width: v.pipe(v.number(), v.integer(), v.minValue(1)),
		height: v.pipe(v.number(), v.integer(), v.minValue(1))
	}),
	boxes: v.array(
		v.object({
			x1: coordinate,
			y1: coordinate,
			x2: coordinate,
			y2: coordinate,
			label: v.nullable(v.string()),
			confidence: v.nullable(coordinate),
			trackId: v.nullable(v.pipe(v.number(), v.integer())),
			/** Points around a tracked individual when the detector's model segments. */
			outline: v.array(v.tuple([coordinate, coordinate])),
			identity: v.nullable(identitySchema)
		})
	)
});

/** The web app adds the configured label to the detector's frame. */
export type LivePreviewFrame = v.InferOutput<typeof frameSchema> & {
	ruleLabel: string;
	rulePreset?: string;
};

/** One connection carries the frames of every visible camera, so each names its camera. */
export type CameraOverlayFrame = LivePreviewFrame & { cameraId: string };

export type DetectionBox = LivePreviewFrame['boxes'][number];

/** How a frame's picture is fitted within an overlay of the given size: what one of its pixels
 * measures there, and where its left and top are. */
export function pictureFit(image: LivePreviewFrame['image'], width: number, height: number) {
	const scale = Math.min(width / image.width, height / image.height);
	return {
		scale,
		left: (width - image.width * scale) / 2,
		top: (height - image.height * scale) / 2
	};
}

/** Who an unnamed one probably is: the name it resembles most. */
export function identityGuess(identity: Identity): string | undefined {
	return identity.candidates.at(0)?.name;
}

/** Its name, or while it has none, the names it resembles, likeliest first: a guess. */
export function identityNames(identity: Identity): string[] {
	return identity.name !== null ? [identity.name] : identity.candidates.map(({ name }) => name);
}

/** `412` when recognised, `412 / 233?` when those are only guesses, nothing before there is one. */
export function identityLabel(identity: DetectionBox['identity']): string | null {
	if (!identity) return null;
	const names = identityNames(identity).join(' / ');
	return names ? names + (identity.name === null ? '?' : '') : null;
}

/** A box the detector follows to tell who it is: one it outlines or has kept pictures of. A dot
 * marks it, with its name beside it once it has one; any other box is drawn as a box. */
export function isIndividual(box: DetectionBox): boolean {
	return box.identity !== null || box.outline.length > 2;
}

/** Whether an individual's name stands left of it: unless the left has no room for a name this
 * wide and the right has, as the detector draws it on the pictures it sends. */
export function nameOnLeft(box: DetectionBox, imageWidth: number, nameWidth: number): boolean {
	return box.x1 >= nameWidth || box.x2 + nameWidth > imageWidth;
}

export function detectionBoxLabel(box: DetectionBox): string {
	const identity = identityLabel(box.identity);
	return [
		identity ?? box.label,
		identity !== null || box.confidence === null ? null : `${Math.round(box.confidence * 100)}%`,
		box.trackId === null ? null : `#${box.trackId}`
	]
		.filter((part) => part !== null)
		.join(' · ');
}

/** Clears the boxes of one camera's rule, or of every camera when it names none. */
export interface LivePreviewStatus {
	ruleId?: string;
	cameraId?: string;
}
