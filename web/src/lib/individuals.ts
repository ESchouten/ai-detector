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
}

/**
 * A name a reader read on a sighting, such as the number on the tag it wears, which named its
 * track: read from read-<reader>-found.jpg, which is the part `box` (x1, y1, x2, y2) of
 * read-<reader>-picture.jpg.
 */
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
	/** Whether an identity provider or reader gives the name, which would come back after renaming. */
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

/** A name a sighting came with whose pictures look like another individual's. */
export interface Suspect {
	given: string;
	suggested: string;
}

/** Who is on a camera, as the detector wrote it last. */
export interface CameraSeen {
	updated: string;
	names: string[];
	unnamed: number;
}

/** What the detector writes for this application; its cameras go by their 12-character source key. */
export interface SeenSnapshot {
	/** From which likeness on it names by itself; null while it can only suggest. */
	threshold: number | null;
	/** The same in infrared light; null before anyone was seen in it. */
	gray: { threshold: number | null } | null;
	cameras: Record<string, CameraSeen>;
	last: Record<string, { camera: string; seen: string }>;
	suspects: (Suspect & { id: string })[];
}

export interface SeenAcross extends Pick<SeenSnapshot, 'threshold' | 'gray'> {
	/** The cameras individuals are followed on, with who is there now. */
	cameras: { id: string; label: string; names: string[]; unnamed: number }[];
	last: Record<string, { label: string; seen: string }>;
	suspects: (Suspect & { sighting: Sighting })[];
}

export interface IndividualsOverview {
	named: NamedIndividual[];
	/** Whether any of them has pictures in colour, or from before that was kept. */
	hasColour: boolean;
}

/**
 * On which pictures alerts only suggest names, for want of pictures that tell the individuals
 * apart surely enough: all of them, or those at night or by day alone.
 */
export function suggestsOnly(
	{ named, hasColour }: IndividualsOverview,
	{ threshold, gray }: Pick<SeenSnapshot, 'threshold' | 'gray'>
): 'always' | 'night' | 'day' | null {
	const night = gray?.threshold ?? null;
	if (threshold === null && night === null) return named.length ? 'always' : null;
	if (threshold === null) return hasColour ? 'day' : null;
	return gray && night === null ? 'night' : null;
}

export const sightingIdInput = v.pipe(v.string(), v.regex(/^[a-f0-9]{32}$/));

export const individualNameInput = v.pipe(
	v.string(),
	v.trim(),
	v.minLength(1, () => 'Enter a name or number.'),
	v.maxLength(40, () => 'Use at most 40 characters.')
);

export const nameSightingsInput = v.object({
	sightings: v.array(sightingIdInput),
	name: individualNameInput,
	/** Whether the name was a Yes to the detector's guess. */
	confirmed: v.boolean()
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
	/** How it goes on each camera it is used on, by camera ID. */
	cameras: Record<string, PlaceOnCamera>;
}

export interface PlaceOnCamera {
	/** The point where an individual comes out of it; null while the detector looks for that. */
	exit: PicturePoint | null;
	/** Whether a person marked that point. */
	marked: boolean;
	/** How many let-outs the detector has counted so far to find it. */
	counted: number;
	tally: PlaceTally | null;
}

/**
 * The places a provider knows and those that are set on a camera, each with how it goes on those
 * cameras. What the detector wrote of a place that is no longer set there does not count.
 */
export function providerPlaces(
	known: Omit<ProviderPlace, 'cameras'>[],
	streams: { id: string; source: string }[],
	exits: Record<string, Record<string, PicturePoint | 'auto'>>,
	found: Record<string, Record<string, { exit: PicturePoint | null; windows?: number }>>,
	tallies: Record<string, Record<string, PlaceTally>>
): ProviderPlace[] {
	const places = new Map(
		known.map((place): [string, ProviderPlace] => [place.name, { ...place, cameras: {} }])
	);
	for (const { id, source } of streams)
		for (const [name, set] of Object.entries(exits[source] ?? {})) {
			const gone = { name, kind: null, driver: null, connected: false, last: null, cameras: {} };
			const place: ProviderPlace = places.get(name) ?? gone;
			places.set(name, place);
			const finding = found[source]?.[name];
			place.cameras[id] = {
				exit: set === 'auto' ? (finding?.exit ?? null) : set,
				marked: set !== 'auto',
				counted: finding?.windows ?? 0,
				tally: tallies[source]?.[name] ?? null
			};
		}
	return [...places.values()];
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

/** Agrigate's farm service found on the network, and whether it asks for a token. */
export type FoundProvider = { url: string; token: boolean };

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
	/** The point a person marked, `'auto'` to find it on this camera, or `null` to turn it off there. */
	exit: v.union([v.tuple([fraction, fraction]), v.literal('auto'), v.null()])
});

/** The cameras the readers read, by their IDs. */
export const readerCamerasInput = v.array(v.pipe(v.string(), v.minLength(1)));

/** A point in a picture, as fractions of its width and height. */
export type PicturePoint = [number, number];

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
