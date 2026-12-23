import type { LiveBox, LiveFrame, LiveIdentity } from './generated/contract.js';

/** The web app adds the configured label to the detector's frame. */
export type LivePreviewFrame = LiveFrame & {
	ruleLabel: string;
	rulePreset?: string;
};

/** One connection carries the frames of every visible camera, so each names its camera. */
export type CameraOverlayFrame = LivePreviewFrame & { cameraId: string };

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
export function identityGuess(identity: LiveIdentity): string | undefined {
	return identity.candidates.at(0)?.name;
}

/** Its name, or while it has none, the names it resembles, likeliest first: a guess. */
export function identityNames(identity: LiveIdentity): string[] {
	return identity.name !== null ? [identity.name] : identity.candidates.map(({ name }) => name);
}

/** `412` when recognised, `412 / 233?` when those are only guesses, nothing before there is one. */
export function identityLabel(identity: LiveIdentity | null): string | null {
	if (!identity) return null;
	const names = identityNames(identity).join(' / ');
	return names ? names + (identity.name === null ? '?' : '') : null;
}

/** A box the detector follows to tell who it is: one it outlines or has kept pictures of. A dot
 * marks it, with its name beside it once it has one; any other box is drawn as a box. */
export function isIndividual(box: LiveBox): boolean {
	return box.identity !== null || box.outline.length > 2;
}

/** Whether an individual's name stands left of it: unless the left has no room for a name this
 * wide and the right has, as the detector draws it on the pictures it sends. */
export function nameOnLeft(box: LiveBox, imageWidth: number, nameWidth: number): boolean {
	return box.x1 >= nameWidth || box.x2 + nameWidth > imageWidth;
}

export function detectionBoxLabel(box: LiveBox): string {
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
