import { isIndividual, type CameraOverlayFrame, type DetectionBox } from './live-preview.ts';

/**
 * How a camera hangs above the floor and looks at it, as the detector found it. Its map lies in
 * metres from the top left, and its pictures are measured from their middle in halves of their
 * width (see the detector's architecture).
 */
export interface CameraView {
	focal: number;
	bend: number;
	tilt: number;
	roll: number;
	height: number;
	x: number;
	y: number;
	turn: number;
}

/** The floor that cameras share, seen from above. */
export interface BarnMap {
	/** The name of its picture, and when that was drawn. */
	picture: string;
	drawn: number;
	/** Its size in metres, that of an individual, and how high the middle of one is. */
	width: number;
	height: number;
	size: number;
	level: number;
	cameras: MappedCamera[];
}

export interface MappedCamera {
	id: string;
	label: string;
	view: CameraView;
	/** Where individuals come out of a provider's place, as fractions of the camera's picture. */
	exits: { name: string; at: Point }[];
}

export type Point = [number, number];

/** Two cameras show one individual when that puts them no further apart than this, in its sizes. */
const SAME = 0.75;
/** How far one has to go, in its sizes, to tell which way it faces. */
const WENT = 0.4;

/** One individual on the map, on however many cameras it is seen. */
export interface Whereabouts {
	/** Its name, or while it has none its track. */
	key: string;
	name: string | null;
	at: Point;
	/** Its box on the camera that is nearest. */
	box: DetectionBox;
}

/**
 * Where on the map something is that a camera shows at x, y in a picture of this size, `level`
 * metres above the floor, and how far that is from the camera; null where it looks at no floor.
 */
export function onMap(
	view: CameraView,
	[x, y]: Point,
	image: { width: number; height: number },
	level: number
): { at: Point; far: number } | null {
	const half = image.width / 2;
	const across = (x - half) / half;
	const below = (y - image.height / 2) / half;
	const bent = Math.min(view.bend * Math.hypot(across, below), 1.5) || 1e-6;
	const straight = Math.tan(bent) / bent / view.focal;
	const [right, under] = turned([across * straight, below * straight], -view.roll);
	const down = Math.sin(view.tilt) + Math.cos(view.tilt) * under;
	if (down <= 0) return null;
	const far = (view.height - level) / down;
	const ahead = Math.cos(view.tilt) - Math.sin(view.tilt) * under;
	const [dx, dy] = turned([ahead * far, right * far], view.turn);
	return { at: [view.x + dx, view.y + dy], far };
}

function turned([x, y]: Point, angle: number): Point {
	const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
	return [x * cos - y * sin, x * sin + y * cos];
}

/**
 * Who is where on the map now: a named individual once, between the places its cameras show it at,
 * the nearer camera counting for more. One without a name is left out where another camera shows
 * someone, since that is mostly the same one.
 */
export function whereabouts(map: BarnMap, frames: CameraOverlayFrame[]): Whereabouts[] {
	const seen = map.cameras
		.flatMap(({ id, view }) =>
			frames
				.filter((frame) => frame.cameraId === id)
				.flatMap(({ image, boxes, ruleId }) =>
					boxes.filter(isIndividual).flatMap((box) => {
						const middle: Point = [(box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2];
						const place = onMap(view, middle, image, map.level);
						return place && within(map, place.at)
							? [{ ...place, id, box, key: `${id}#${ruleId}#${box.trackId}` }]
							: [];
					})
				)
		)
		.sort((a, b) => a.far - b.far);
	const shown: (Whereabouts & { ids: string[] })[] = [];
	const named = Map.groupBy(seen, ({ box }) => box.identity?.name ?? null);
	const unnamed = named.get(null) ?? [];
	named.delete(null);
	for (const [name, places] of named) {
		const weights = places.map(({ far }) => far ** -2);
		const total = weights.reduce((sum, weight) => sum + weight);
		const mean = (axis: 0 | 1) =>
			places.reduce((sum, { at }, index) => sum + at[axis] * weights[index], 0) / total;
		shown.push({
			key: name!,
			name,
			at: [mean(0), mean(1)],
			box: places[0].box,
			ids: places.map(({ id }) => id)
		});
	}
	for (const { key, id, at, box } of unnamed) {
		const taken = shown.some(
			(other) => !other.ids.includes(id) && distance(other.at, at) < SAME * map.size
		);
		if (!taken) shown.push({ key, name: null, at, box, ids: [id] });
	}
	return shown.map(({ key, name, at, box }) => ({ key, name, at, box }));
}

/** Which way individuals face, by where they went since they were last asked for. */
export class Facings {
	#last = new Map<string, { from: Point; facing: number | null }>();

	/** An angle clockwise from the right, or null before it went anywhere. */
	of(name: string, at: Point, size: number): number | null {
		const last = this.#last.get(name) ?? { from: at, facing: null };
		if (distance(last.from, at) >= WENT * size) {
			const angle = Math.atan2(at[1] - last.from[1], at[0] - last.from[0]);
			// The short way round from the one before.
			const rounds = last.facing === null ? 0 : (last.facing - angle) / (2 * Math.PI);
			last.facing = angle + 2 * Math.PI * Math.round(rounds);
			last.from = at;
		}
		this.#last.set(name, last);
		return last.facing;
	}
}

function distance([x, y]: Point, [u, v]: Point): number {
	return Math.hypot(u - x, v - y);
}

function within({ width, height }: BarnMap, [x, y]: Point): boolean {
	return x >= 0 && y >= 0 && x <= width && y <= height;
}
