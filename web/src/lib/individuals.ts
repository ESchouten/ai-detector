import * as v from 'valibot';

/** One track's pictures from one event, as the detector saved them. */
export interface Sighting {
	id: string;
	/** The source time of the event, in the detector computer's local time. */
	seen: string;
	/** How many pictures it has: crop-1.jpg and onwards. */
	crops: number;
	/** Each picture's outline as [x, y] points in its pixels; none without segmentation. */
	outlines: [number, number][][];
	/**
	 * The names the detector's readers read on it, such as the number on the tag it wears, each of
	 * which names its track: read from read-<reader>-found.jpg, which is the part `box` (x1, y1, x2,
	 * y2) of read-<reader>-picture.jpg.
	 */
	reads: SightingRead[];
}

export interface SightingRead {
	/** The reader's name in the configuration, such as `ear-tag`. */
	reader: string;
	name: string;
	box: [number, number, number, number];
}

export interface NamedIndividual {
	name: string;
	/** Its latest sightings first; only the first few are in `shown`. */
	ids: string[];
	shown: Sighting[];
	/** On how many days its named sightings were seen. */
	days: number;
	/** True when any current sighting under this name came from an identity provider or reader. */
	provided: boolean;
}

/**
 * Matches `wanted` against `existing` ignoring case when an exact match is absent, using sorted
 * order as a deterministic tie-break.
 */
export function canonicalName(wanted: string, existing: Iterable<string>): string {
	const list = [...existing];
	if (list.includes(wanted)) return wanted;
	const lower = wanted.toLowerCase();
	const match = list
		.filter((candidate) => candidate.toLowerCase() === lower)
		.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))[0];
	return match ?? wanted;
}

/**
 * From how many days an individual needs named sightings. With fewer it is recognised less often,
 * and with one or two named sightings it is given the name of one that looks like it.
 */
export const DAYS_WANTED = 3;

/** After this long without an update, a camera's live seen.json snapshot is stale. */
export const STALE_SEEN_MS = 120_000;

/** Whether a camera's `seen.json` snapshot is recent enough to show as currently present. */
export function isSeenFresh(updated: string | null, now = Date.now()): boolean {
	if (!updated) return false;
	const parsed = Date.parse(updated);
	return Number.isFinite(parsed) && now - parsed <= STALE_SEEN_MS;
}

export interface SuspectSighting {
	id: string;
	given: string;
	suggested: string;
	quarantined: boolean;
}

export interface SuspectAcross {
	sighting: Sighting;
	reference: Sighting | null;
	given: string;
	suggested: string;
	quarantined: boolean;
}

export interface SeenIndividual {
	name: string;
	sighting: string;
	since: string;
	seen: string;
}

export interface CameraSeen {
	updated: string;
	individuals: SeenIndividual[];
	unnamed: number;
}

export interface LastSeen {
	/** Camera's 12-character source key. */
	camera: string;
	seen: string;
	sighting: string;
}

export interface GraySeen {
	threshold: number | null;
}

export interface SeenSnapshot {
	threshold: number | null;
	gray: GraySeen | null;
	cameras: Record<string, CameraSeen>;
	last: Record<string, LastSeen>;
	suspects: SuspectSighting[];
	quarantined: string[];
}

export interface CameraSeenAcross {
	id: string;
	label: string;
	updated: string | null;
	individuals: SeenIndividual[];
	unnamed: number;
}

export interface LastSeenAcross {
	camera: string;
	cameraLabel: string;
	seen: string;
	sighting: string;
}

export interface SeenAcross {
	threshold: number | null;
	gray: GraySeen | null;
	cameras: CameraSeenAcross[];
	last: Record<string, LastSeenAcross>;
	suspects: SuspectAcross[];
}

export interface IndividualsOverview {
	unnamed: number;
	named: NamedIndividual[];
	/** On how many days the named sightings were seen; recognition needs two. */
	namedDays: number;
}

export const sightingIdInput = v.pipe(v.string(), v.regex(/^[a-f0-9]{32}$/));

export const individualNameInput = v.pipe(
	v.string(),
	v.trim(),
	v.minLength(1, () => 'Enter a name or number.'),
	v.maxLength(40, () => 'Use at most 40 characters.')
);

export const nameSightingsInput = v.object({
	sightings: v.pipe(
		v.array(sightingIdInput),
		v.minLength(1, () => 'Keep at least one picture to name.')
	),
	name: individualNameInput,
	/** Whether the name was a Yes to the detector's guess. */
	confirmed: v.boolean()
});

export const renameIdentityInput = v.object({
	from: individualNameInput,
	to: individualNameInput
});

/** A place where an identity provider says who is, such as a milking robot or a feeding station. */
export interface ProviderPlace {
	name: string;
	/** What the provider says the place is, such as `milkingRobot`; null for one it no longer knows, which can still be marked. */
	kind: string | null;
	/** What the provider reads the place through, such as Agrigate's driver `astronaut` for a robot's own messages; null when it does not say. */
	driver: string | null;
	/** Whether the provider hears from the place now. */
	connected: boolean;
	/** Who the place identified last, and when, in milliseconds since 1970; null before anyone. */
	last: { name: string; at: number } | null;
	/** The point where an individual comes out of it in camera pictures, by camera ID. */
	exits: Record<string, PicturePoint>;
	/** Cameras where the user explicitly turned this place off (`exits[source][place] = false`). */
	ignored: Record<string, boolean>;
	/** Where the detector found that by itself, on the cameras where nobody marked the place. */
	found: Record<string, PicturePoint>;
	/** How many let-outs the detector has counted so far while finding the exit, per camera ID. */
	finding: Record<string, number>;
	/** Where it stands itself, on the cameras where an earlier version marked that too. */
	areas: Record<string, [number, number][]>;
	/** How its naming goes on the cameras where it is marked, once the detector has watched it. */
	named: Record<string, PlaceTally>;
}

/**
 * How many individuals a place let out while the detector watched it on a camera, as far back as
 * the provider remembers, and how many of them got its name there.
 */
export interface PlaceTally {
	left: number;
	named: number;
}

/** Why the provider's places are not listed: no answer that is understood, or a refused token. */
export type ProviderProblem = 'unreachable' | 'token';

/** Where Agrigate's farm service answers when it runs on this computer. */
export const AGRIGATE_ADDRESS = 'http://localhost:8099';

/** Agrigate's farm service: where it answers, and its token when it asks for one. */
export const providerInput = v.nullable(
	v.object({
		url: v.pipe(
			v.string(),
			v.trim(),
			v.url(() => 'Use an address that starts with http:// or https://.'),
			v.regex(/^https?:\/\//i, () => 'Use an address that starts with http:// or https://.')
		),
		token: v.pipe(v.string(), v.trim())
	})
);

const fraction = v.pipe(v.number(), v.minValue(0), v.maxValue(1));
const areaInput = v.array(v.tuple([fraction, fraction]));

/** Where an individual comes out of a place, in a camera's picture. */
export const placeInput = v.object({
	camera: v.string(),
	place: v.pipe(v.string(), v.trim(), v.minLength(1)),
	/** The point a person marked, `false` to leave the place off on this camera, or `null` to clear it. */
	exit: v.union([v.tuple([fraction, fraction]), v.literal(false), v.null()])
});

/** A point in a picture, as fractions of its width and height. */
export type PicturePoint = [number, number];

/**
 * Where an individual comes out of a place: the point as marked, or the middle of the area an
 * earlier version marked, which is how the detector reads it.
 */
export function exitPoint(marked: PicturePoint | PicturePoint[]): PicturePoint {
	const corners = (typeof marked[0] === 'number' ? [marked] : marked) as PicturePoint[];
	const middle = (axis: 0 | 1) =>
		corners.reduce((sum, corner) => sum + corner[axis], 0) / corners.length;
	return [middle(0), middle(1)];
}

/** The identity preset to turn on, in one of its modes, and the cameras its detector watches. */
export const identityInput = v.object({
	id: v.nullable(v.string()),
	mode: v.optional(v.string(), ''),
	autoUpdate: v.optional(v.boolean(), true),
	watched: v.optional(
		v.object({
			source: v.array(v.string()),
			areas: v.optional(v.record(v.string(), v.pipe(areaInput, v.minLength(3))))
		})
	)
});
