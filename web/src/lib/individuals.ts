import * as v from 'valibot';
import type {
	ExitsFile,
	PlacesFile,
	ReadRecord,
	SeenFile,
	SightingFile,
	SuspectSighting,
	Tally
} from './generated/contract.ts';
import type { Camera } from './schema.ts';

/** A kind of individual, such as cows: what a name means belongs to its kind. */
export interface IndividualKind {
	/** What the settings call it, such as `cow`. */
	id: string;
	name: string;
	/** Whether they are followed now; if not, their names and pictures are still kept. */
	followed: boolean;
	/** Whether a model recognises them; without it, one has only the name it was given. */
	recognised: boolean;
	/** Whether an identity provider can name them at its places. */
	places: boolean;
}

/** One track's pictures, as pages show them. */
export interface Sighting extends Pick<SightingFile, 'id' | 'seen' | 'crops'> {
	kind: string;
	/** Each picture's outline as the points of a polygon; a list has only that of the first. */
	outlines: string[];
}

/** A name a reader was sure of on a sighting, such as the number on the tag it wears. */
export interface SightingRead {
	/** The reader's name in the configuration, such as `ear-tag`. */
	reader: string;
	name: string;
	box: NonNullable<ReadRecord['box']>;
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

export interface SeenAcross extends Pick<SeenFile, 'threshold' | 'gray'> {
	/** The cameras individuals are followed on, with who is there now. */
	cameras: { id: string; name: string; names: string[]; unnamed: number }[];
	/** The name of the camera each was last seen on, and when. */
	last: Record<string, { camera: string; seen: string }>;
	suspects: (Omit<SuspectSighting, 'id'> & { sighting: Sighting })[];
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
	{ threshold, gray }: Pick<SeenFile, 'threshold' | 'gray'>
): 'always' | 'night' | 'day' | null {
	const night = gray?.threshold ?? null;
	if (threshold === null && night === null) return named.length ? 'always' : null;
	if (threshold === null) return hasColour ? 'day' : null;
	return gray && night === null ? 'night' : null;
}

/** The ID of a kind of individual, which is also the name of its folder. */
export const kindInput = v.pipe(v.string(), v.regex(/^[a-z0-9][a-z0-9-]{0,31}$/));

const sightingId = v.pipe(v.string(), v.regex(/^[a-f0-9]{32}$/));
export const sightingInput = v.object({ kind: kindInput, id: sightingId });

export const individualNameInput = v.pipe(
	v.string(),
	v.trim(),
	v.minLength(1, () => 'Enter a name or number.'),
	v.maxLength(40, () => 'Use at most 40 characters.')
);

export const sightingsInput = v.object({ kind: kindInput, sightings: v.array(sightingId) });

export const nameSightingsInput = v.object({
	...sightingsInput.entries,
	name: individualNameInput,
	/** Whether the name was a Yes to the detector's guess. */
	confirmed: v.boolean()
});

export const individualInput = v.object({ kind: kindInput, name: individualNameInput });

/** A named individual, or with `null` every one of the kind. */
export const removeIdentityInput = v.object({
	kind: kindInput,
	name: v.nullable(individualNameInput)
});

/** A place where an identity provider says who is, such as a milking robot or a feeding station. */
export interface ProviderPlace {
	name: string;
	/** What the provider calls such a place, such as Milking robot, or nothing; null for one it no longer knows, which can still be marked. */
	kind: string | null;
	/** The program through which the provider knows, where that is not the place itself; null when it is, or is not known. */
	program: string | null;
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
	tally: Tally | null;
}

/**
 * The places a provider knows and those that are set on a camera, each with how it goes on those
 * cameras. What the detector wrote of a place that is no longer set there does not count.
 */
export function providerPlaces(
	known: Omit<ProviderPlace, 'cameras'>[],
	cameras: Record<string, Pick<Camera, 'exits'>>,
	found: ExitsFile['exits'],
	tallies: PlacesFile['places']
): ProviderPlace[] {
	const places = new Map(
		known.map((place): [string, ProviderPlace] => [place.name, { ...place, cameras: {} }])
	);
	for (const [id, { exits }] of Object.entries(cameras))
		for (const [name, set] of Object.entries(exits?.agrigate ?? {})) {
			const gone = { name, kind: null, program: null, connected: false, last: null, cameras: {} };
			const place: ProviderPlace = places.get(name) ?? gone;
			places.set(name, place);
			const finding = found[id]?.[name];
			place.cameras[id] = {
				exit: set === 'auto' ? (finding?.exit ?? null) : set,
				marked: set !== 'auto',
				counted: finding?.let_outs.length ?? 0,
				tally: tallies[id]?.[name] ?? null
			};
		}
	return [...places.values()];
}

/** Why the provider's places are not listed: no answer that is understood, or a refused token. */
export type ProviderProblem = 'unreachable' | 'token';

/** A system that a provider reads itself, such as the program that manages a herd. */
export interface ProviderConnection {
	id: string;
	name: string;
	online: boolean;
	/**
	 * Its login is refused, it does not answer, or it does but not with all that is read of it. Not
	 * online and nothing wrong: the provider is still connecting to it.
	 */
	problem: 'login' | 'unreachable' | 'unexpected' | null;
	/** What the provider says of that, in its own words. */
	said: string;
}

/** What people are told when a provider, or a system it reads, has been away for a while. */
export interface ProviderNotice {
	/** The kind of individuals that get no names from it now. */
	kind: string;
	title: string;
	detail: string;
}

/** Where Agrigate answers when it runs on this computer. */
export const AGRIGATE_ADDRESS = 'http://localhost:8099';

/** Agrigate found on the network, and whether it asks for a token. */
export type FoundProvider = { url: string; token: boolean };

/** Agrigate: where it answers, and its token when it asks for one. */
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
const point = v.tuple([fraction, fraction]);

/** Where an individual comes out of a place, in a camera's picture. */
export const placeInput = v.object({
	camera: v.string(),
	place: v.pipe(v.string(), v.trim(), v.minLength(1)),
	/** The point a person marked, `'auto'` to find it on this camera, or `null` to turn it off there. */
	exit: v.union([point, v.literal('auto'), v.null()])
});

/** The cameras the readers of a kind read, by their IDs. */
export const readerCamerasInput = v.object({
	kind: kindInput,
	cameras: v.array(v.pipe(v.string(), v.minLength(1)))
});

/** A point in a picture, as fractions of its width and height. */
export type PicturePoint = [number, number];

/** The identity preset to turn on, in one of its modes, and the cameras its detector watches. */
export const identityInput = v.object({
	id: v.string(),
	mode: v.optional(v.string(), ''),
	autoUpdate: v.optional(v.boolean(), true),
	/** By camera ID, each with the area it is watched in if that is a part of the picture. */
	watched: v.optional(
		v.record(
			v.string(),
			v.object({ area: v.nullish(v.tupleWithRest([point, point, point], point)) })
		)
	)
});
