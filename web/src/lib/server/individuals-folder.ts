import { readdir, stat } from 'node:fs/promises';
import path from 'node:path';
import type { CameraView } from '../barn-map.ts';
import {
	canonicalName,
	type IndividualsOverview,
	type PlaceTally,
	type SeenSnapshot,
	type Sighting,
	type SightingRead
} from '../individuals.ts';
import { isMissingFile, readJson, writeJson } from './json-file.ts';

/** How many pictures each named individual lists at first, and how many doubted names are asked about. */
const PICTURES_SHOWN = 12;
const SUSPECTS_SHOWN = 24;
const SIGHTING_ID = /^[a-f0-9]{32}$/;
const MAP_PICTURE = /^map-[a-f0-9]{64}\.webp$/;
const PICTURE = /^(crop-[1-9]\d*|read-[a-z][a-z0-9-]*-(picture|found))\.jpg$/;

/** What people said of the sightings. */
interface NamesFile {
	version: 1;
	names: Record<string, string>;
	/** Those named by a Yes to the detector's guess; its threshold check never asks with them. */
	confirmed?: string[];
	/** Those a person took a provider's name off. */
	unnamed?: string[];
	/** Those without a name that a person threw away; the detector removes them. */
	discarded?: string[];
}

/** The name a sighting has, and who gave it: `person`, or a provider or reader by its name. */
interface Given {
	name: string;
	by: string;
	confirmed?: boolean;
}

/** What the sightings are called, as people and the detector left it. */
interface Names {
	/** What a person called them. */
	own: Record<string, string>;
	/** The names they came with, also where a person said otherwise since. */
	provided: Record<string, Given>;
	/** What each is called now: by a person, or else as it came, unless a person took that off. */
	given: Map<string, Given>;
	confirmed: Set<string>;
	unnamed: Set<string>;
	discarded: Set<string>;
}

/** What the detector's readers keep in a sighting, by reader; only a name one is sure of is shown. */
interface ReadsFile {
	readers: Record<string, { name: string | null; box: [number, number, number, number] | null }>;
}

/** Per camera address and place: its exit once the detector found it, and the let-outs counted for that. */
export type FoundExits = Record<
	string,
	Record<string, { exit: [number, number] | null; windows?: number }>
>;
export type PlaceTallies = Record<string, Record<string, PlaceTally>>;

/** A floor that cameras share, from above, as the detector drew it: see `BarnMap`. */
interface FloorMap {
	/** By the cameras' source keys. */
	cameras: Record<string, CameraView>;
	width: number;
	height: number;
	size: number;
	level: number;
}

interface SightingFile extends Sighting {
	/** The camera's source key. */
	camera: string;
	/** The class the detector tracked it as, such as `cow`, and the tracker's number. */
	label: string;
	track: number;
	/** Whether it was taken in infrared light; null on older records. */
	monochrome: boolean | null;
}

export interface NamedSighting extends SightingFile {
	name: string;
	/** Who gave the name, as in `Given`. */
	source: string;
	/** True when a person confirmed the detector's own guess rather than typing or picking a name. */
	confirmed: boolean;
}

export class SightingMissingError extends Error {}

const compareNames = (a: string, b: string) => a.localeCompare(b, undefined, { numeric: true });
const days = (sightings: { seen: string }[]) =>
	new Set(sightings.map(({ seen }) => seen.slice(0, 10))).size;

/**
 * The detector's individuals folder (see the detector's architecture). The detector writes
 * sightings and provided.json, and removes discarded or expired unnamed sightings; this service
 * writes only names.json, whole, one change at a time, and exits.json when an exit is to be found
 * again.
 */
export class IndividualsFolder {
	readonly directory: string;
	#changes: Promise<unknown> = Promise.resolve();
	/** What is listed of every sighting: a sighting never changes, and there can be thousands. */
	#summaries = new Map<string, Pick<SightingFile, 'seen' | 'monochrome'>>();

	constructor(directory: string) {
		this.directory = directory;
	}

	#file(...names: string[]): string {
		return path.join(this.directory, ...names);
	}

	/** How the naming at each place goes, as the detector wrote it last. */
	async tallies(): Promise<PlaceTallies> {
		return (await readJson<{ places: PlaceTallies }>(this.#file('places.json')))?.places ?? {};
	}

	async exits(): Promise<FoundExits> {
		return (await readJson<{ exits: FoundExits }>(this.#file('exits.json')))?.exits ?? {};
	}

	async #changeExits(change: (exits: FoundExits) => void): Promise<void> {
		const exits = await this.exits();
		const before = JSON.stringify(exits);
		change(exits);
		if (JSON.stringify(exits) !== before)
			await writeJson(this.#file('exits.json'), { version: 1, exits });
	}

	/** Has the detector, started again, find a place's exit on a camera anew. */
	forgetExit(source: string, place: string): Promise<void> {
		return this.#changeExits((exits) => {
			delete exits[source]?.[place];
		});
	}

	/** What is kept of finding exits on a camera follows it to its new address. */
	moveExits(from: string, to: string): Promise<void> {
		return this.#changeExits((exits) => {
			if (!exits[from]) return;
			exits[to] = exits[from];
			delete exits[from];
		});
	}

	/**
	 * The floors that cameras share, each with its picture and when the detector drew that. One
	 * whose picture is gone is left out: the detector draws it again.
	 */
	async maps(): Promise<(FloorMap & { picture: string; drawn: number })[]> {
		const file = await readJson<{ maps: Record<string, FloorMap> }>(this.#file('maps.json'));
		const maps = await Promise.all(
			Object.entries(file?.maps ?? {}).map(async ([name, map]) => {
				const picture = `map-${name}.webp`;
				try {
					return { ...map, picture, drawn: (await stat(this.#file(picture))).mtimeMs };
				} catch (error) {
					if (isMissingFile(error)) return null;
					throw error;
				}
			})
		);
		return maps.filter((map) => map !== null);
	}

	mapPicture(picture: string): string | null {
		return MAP_PICTURE.test(picture) ? this.#file(picture) : null;
	}

	/** Who is on each camera, by its key, and where each named individual was last seen. */
	async seen(): Promise<SeenSnapshot> {
		return {
			threshold: null,
			gray: null,
			cameras: {},
			last: {},
			suspects: [],
			...(await readJson<SeenSnapshot>(this.#file('seen.json')))
		};
	}

	async #sightingIds(): Promise<Set<string>> {
		let names: string[] = [];
		try {
			names = await readdir(this.#file('sightings'));
		} catch (error) {
			if (!isMissingFile(error)) throw error;
		}
		const ids = new Set(names.filter((name) => SIGHTING_ID.test(name)));
		for (const id of this.#summaries.keys()) if (!ids.has(id)) this.#summaries.delete(id);
		return ids;
	}

	async #sighting(id: string): Promise<SightingFile | null> {
		const file = await readJson<SightingFile>(this.#file('sightings', id, 'sighting.json'));
		return (
			file && { ...file, id, outlines: file.outlines ?? [], monochrome: file.monochrome ?? null }
		);
	}

	async #summary(id: string) {
		let summary = this.#summaries.get(id);
		if (!summary) {
			const file = await this.#sighting(id);
			if (!file) return null;
			summary = { seen: file.seen, monochrome: file.monochrome };
			this.#summaries.set(id, summary);
		}
		return summary;
	}

	/** A sighting as pages show it, without what the detector keeps for itself. */
	async #shown(id: string): Promise<Sighting | null> {
		const file = await this.#sighting(id);
		return file && { id, seen: file.seen, crops: file.crops, outlines: file.outlines };
	}

	async #names(): Promise<Names> {
		const [file, kept] = await Promise.all([
			readJson<NamesFile>(this.#file('names.json')),
			readJson<{ names: Record<string, Given> }>(this.#file('provided.json'))
		]);
		const own = file?.names ?? {};
		const provided = kept?.names ?? {};
		const confirmed = new Set(file?.confirmed);
		const unnamed = new Set(file?.unnamed);
		const given = new Map(Object.entries(provided).filter(([id]) => !unnamed.has(id)));
		for (const [id, name] of Object.entries(own))
			given.set(id, { name, by: 'person', confirmed: confirmed.has(id) });
		return { own, provided, given, confirmed, unnamed, discarded: new Set(file?.discarded) };
	}

	/**
	 * The name of a sighting for filtering recordings: `null` when it is gone, and `undefined` for
	 * one without a name, whose recording can still tell the name of then.
	 */
	async nameLookup(): Promise<(sighting: string) => string | null | undefined> {
		const [ids, { given, discarded }] = await Promise.all([this.#sightingIds(), this.#names()]);
		return (id) => (ids.has(id) && !discarded.has(id) ? given.get(id)?.name : null);
	}

	/** The names that are given now, in order. */
	async nameList(): Promise<string[]> {
		const { given } = await this.#names();
		return [...new Set([...given.values()].map(({ name }) => name))].sort(compareNames);
	}

	async sightingCounts(): Promise<{ named: number; other: number }> {
		const [ids, { given }] = await Promise.all([this.#sightingIds(), this.#names()]);
		const named = [...ids].filter((id) => given.has(id)).length;
		return { named, other: ids.size - named };
	}

	/** Every named individual with its latest sightings first. */
	async overview(): Promise<IndividualsOverview> {
		const [ids, { given, provided }] = await Promise.all([this.#sightingIds(), this.#names()]);
		const sightings = await Promise.all(
			[...given]
				.filter(([id]) => ids.has(id))
				.map(async ([id, { name }]) => {
					const summary = await this.#summary(id);
					return summary && { id, name, ...summary };
				})
		);
		const named = sightings.filter((item) => item !== null);
		const byName = Map.groupBy(named, ({ name }) => name);
		return {
			named: await Promise.all(
				[...byName.entries()]
					.sort(([a], [b]) => compareNames(a, b))
					.map(async ([name, own]) => {
						own.sort((a, b) => b.seen.localeCompare(a.seen));
						const shown = own.slice(0, PICTURES_SHOWN).map(({ id }) => this.#shown(id));
						return {
							name,
							ids: own.map(({ id }) => id),
							shown: (await Promise.all(shown)).filter((item) => item !== null),
							days: days(own),
							provided: own.some(
								({ id }) => provided[id]?.name === name && provided[id].by !== 'person'
							)
						};
					})
			),
			hasColour: named.some(({ monochrome }) => !monochrome)
		};
	}

	/** The doubted names that a person has not looked at yet, with the sightings they are of. */
	async suspects(doubted: SeenSnapshot['suspects']) {
		const { own, given } = await this.#names();
		const pending = doubted.filter(({ id }) => given.has(id) && !(id in own));
		const found = await Promise.all(
			pending.slice(0, SUSPECTS_SHOWN).map(async ({ id, ...suspect }) => {
				const sighting = await this.#shown(id);
				return sighting && { ...suspect, sighting };
			})
		);
		return found.filter((item) => item !== null);
	}

	/**
	 * Every named sighting as the detector saved it, with its name and who gave that: what a model
	 * is trained with. Doubted names are left out until a person confirms or changes them.
	 */
	async named(): Promise<NamedSighting[]> {
		const [{ own, given }, { suspects }] = await Promise.all([this.#names(), this.seen()]);
		const doubted = new Set(suspects.map(({ id }) => id).filter((id) => !(id in own)));
		const named = await Promise.all(
			[...given]
				.filter(([id]) => !doubted.has(id))
				.map(async ([id, { name, by, confirmed = false }]) => {
					const file = await this.#sighting(id);
					return file && { ...file, name, source: by, confirmed };
				})
		);
		return named.filter((item) => item !== null);
	}

	/** One sighting with its name and what was read on it, or null once it is gone. */
	async sighting(
		id: string
	): Promise<(Sighting & { name: string | null; reads: SightingRead[] }) | null> {
		if (!SIGHTING_ID.test(id)) return null;
		const [sighting, { given }, read] = await Promise.all([
			this.#shown(id),
			this.#names(),
			readJson<ReadsFile>(this.#file('sightings', id, 'reads.json'))
		]);
		const reads = Object.entries(read?.readers ?? {}).flatMap(([reader, { name, box }]) =>
			name && box ? [{ reader, name, box }] : []
		);
		return sighting && { ...sighting, name: given.get(id)?.name ?? null, reads };
	}

	#change<T>(update: (names: Names, ids: Set<string>) => T): Promise<T> {
		const change = this.#changes.then(async () => {
			const [names, ids] = await Promise.all([this.#names(), this.#sightingIds()]);
			const result = update(names, ids);
			const { own, provided, confirmed, unnamed, discarded } = names;
			// Only a sighting that came with a name can have that taken off, and only one without a
			// name is thrown away, which is listed until the detector removed it.
			const off = [...unnamed].filter((id) => id in provided && !(id in own));
			const named = (id: string) => id in own || (id in provided && !off.includes(id));
			await writeJson(this.#file('names.json'), {
				version: 1,
				names: own,
				confirmed: [...confirmed],
				unnamed: off,
				discarded: [...discarded].filter((id) => ids.has(id) && !named(id))
			} satisfies NamesFile);
			return result;
		});
		this.#changes = change.catch(() => undefined);
		return change;
	}

	/**
	 * Gives sightings one name, in the spelling other sightings have it when that differs only by
	 * case. `confirmed` says it was a Yes to the detector's own guess, not typed or picked.
	 */
	name(sightings: string[], name: string, confirmed = false): Promise<string> {
		return this.#change((names, ids) => {
			if (!sightings.every((id) => ids.has(id)))
				throw new SightingMissingError('A picture to name no longer exists. Reload the page.');
			const others = [...names.given].filter(([id]) => !sightings.includes(id));
			const spelled = others.map(([, given]) => given.name);
			const chosen = canonicalName(name, spelled);
			for (const id of sightings) {
				names.own[id] = chosen;
				if (confirmed) names.confirmed.add(id);
				else names.confirmed.delete(id);
			}
			return chosen;
		});
	}

	/** Takes the names off sightings, also those they came with. */
	unname(sightings: string[]): Promise<void> {
		return this.#change((names) => {
			for (const id of sightings) {
				delete names.own[id];
				names.confirmed.delete(id);
				names.unnamed.add(id);
			}
		});
	}

	/** Deletes a named individual, or all of them with `null`, and the pictures under the name. */
	remove(name: string | null): Promise<void> {
		return this.#change((names) => {
			for (const [id, given] of names.given) {
				if (name !== null && given.name !== name) continue;
				delete names.own[id];
				names.confirmed.delete(id);
				names.unnamed.add(id);
				names.discarded.add(id);
			}
		});
	}

	/** Where a sighting's picture is, for a picture name such as crop-1.jpg or read-ear-tag-found.jpg. */
	picture(sighting: string, picture: string): string | null {
		return SIGHTING_ID.test(sighting) && PICTURE.test(picture)
			? this.#file('sightings', sighting, picture)
			: null;
	}
}
