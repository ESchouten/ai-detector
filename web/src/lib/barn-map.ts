import type { CameraView, FloorMap, LiveBox, LiveFrame } from './generated/contract.ts';
import { isIndividual } from './live-boxes.ts';

/** The floor that cameras share, seen from above. */
export interface BarnMap extends Omit<FloorMap, 'cameras' | 'places'> {
	/** The kind of individuals it was found by, the name of its picture, and when that was drawn. */
	kind: string;
	picture: string;
	drawn: number;
	cameras: MappedCamera[];
}

export interface MappedCamera {
	id: string;
	name: string;
	view: CameraView;
	/** Where individuals come out of a provider's place, as fractions of the camera's picture. */
	exits: { name: string; at: Point }[];
}

export type Point = [number, number];

/** Two cameras show one individual when that puts them no further apart than this, in its sizes. */
const SAME = 0.75;

/** One individual on the map, on however many cameras it is seen. */
export interface Whereabouts {
	/** Its name, or while it has none its track. */
	key: string;
	at: Point;
	/** Its box on the camera that is nearest. */
	box: LiveBox;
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
export function whereabouts(map: BarnMap, frames: LiveFrame[]): Whereabouts[] {
	const seen = map.cameras
		.flatMap(({ id, view }) =>
			frames
				.filter((frame) => frame.camera === id)
				.flatMap(({ image, boxes, detector }) =>
					boxes.filter(isIndividual).flatMap((box) => {
						const middle: Point = [(box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2];
						const place = onMap(view, middle, image, map.level);
						return place && within(map, place.at)
							? [{ ...place, id, box, key: `${id}#${detector}#${box.track_id}` }]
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
			at: [mean(0), mean(1)],
			box: places[0].box,
			ids: places.map(({ id }) => id)
		});
	}
	for (const { key, id, at, box } of unnamed) {
		const taken = shown.some(
			(other) => !other.ids.includes(id) && distance(other.at, at) < SAME * map.size
		);
		if (!taken) shown.push({ key, at, box, ids: [id] });
	}
	return shown.map(({ key, at, box }) => ({ key, at, box }));
}

/** Rounds in which all that lies apart does so; a crowd without room for everyone stays as it is. */
const ROUNDS = 50;

/**
 * Where to draw what is this wide and high, in metres: on its place, or as little beside it as
 * keeps it on the map and from covering another.
 */
export function apart(map: BarnMap, drawn: { at: Point; size: Point }[]): Point[] {
	const edges: Point = [map.width, map.height];
	const inside = (place: number, size: number, edge: number) =>
		Math.max(size / 2, Math.min(edge - size / 2, place));
	const places = drawn.map(({ at, size }) =>
		at.map((place, axis) => inside(place, size[axis], edges[axis]))
	);
	for (let round = 0; round < ROUNDS; round++) {
		let moved = false;
		for (const [index, one] of places.entries()) {
			for (const [other, two] of places.slice(0, index).entries()) {
				const over = one.map(
					(place, axis) =>
						(drawn[index].size[axis] + drawn[other].size[axis]) / 2 - Math.abs(place - two[axis])
				);
				if (Math.min(...over) < 1e-3) continue;
				const axis = over[0] < over[1] ? 0 : 1;
				const push = ((one[axis] < two[axis] ? -1 : 1) * over[axis]) / 2;
				one[axis] = inside(one[axis] + push, drawn[index].size[axis], edges[axis]);
				two[axis] = inside(two[axis] - push, drawn[other].size[axis], edges[axis]);
				moved = true;
			}
		}
		if (!moved) break;
	}
	return places as Point[];
}

function distance([x, y]: Point, [u, v]: Point): number {
	return Math.hypot(u - x, v - y);
}

function within({ width, height }: BarnMap, [x, y]: Point): boolean {
	return x >= 0 && y >= 0 && x <= width && y <= height;
}
