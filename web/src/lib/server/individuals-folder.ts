import { readdir } from 'node:fs/promises';
import path from 'node:path';
import {
	canonicalName,
	type IndividualsOverview,
	type NamedIndividual,
	type PlaceTally,
	type SeenSnapshot,
	type Sighting,
	type SuspectAcross,
	type SuspectSighting
} from '../individuals.ts';
import { isMissingFile, readJson, writeJson } from './json-file.ts';

/** How many pictures each named individual lists at first. */
const PICTURES_SHOWN = 12;
const SIGHTING_ID = /^[a-f0-9]{32}$/;
const PICTURE = /^(crop-[1-9]\d*|read-[a-z][a-z0-9-]*-(picture|found))\.jpg$/;

interface NamesFile {
	version: 1;
	names: Record<string, string>;
	/** Sightings named by a Yes to the detector's guess; its threshold check never asks with them. */
	confirmed?: string[];
	/** Sightings a person took an identity provider's name off. */
	unnamed?: string[];
	/** Sightings without a name that a person threw away; the detector removes them. */
	discarded?: string[];
}

/** The name its track had when the detector kept a sighting, and who gave it. */
interface Given {
	name: string;
	by: string;
	confirmed?: boolean;
}

/** The names sightings came with, which the detector writes. */
interface ProvidedFile {
	names: Record<string, Given>;
}

/** What the detector's readers keep in a sighting, by reader; only a name one is sure of is shown. */
interface ReadsFile {
	readers: Record<string, { name: string | null; box: [number, number, number, number] | null }>;
}

/** How the naming at an identity provider's places goes, per camera address and place. */
interface PlacesFile {
	places: Record<string, Record<string, PlaceTally>>;
}

/** What the detector counts to find a place's exit on a camera, and the exit once found. */
interface ExitsFile {
	version: 1;
	exits: Record<string, Record<string, { exit: [number, number] | null; windows?: number }>>;
}

interface SeenFile extends SeenSnapshot {
	version: 1;
}

export class SightingMissingError extends Error {}

export class IdentityProtectedError extends Error {}

interface SightingSummary {
	seen: string;
	monochrome: boolean | null;
}

export interface NamedSighting extends Pick<Sighting, 'id' | 'seen' | 'crops' | 'outlines'> {
	/** The camera's source key. */
	camera: string;
	/** The class the detector tracked it as, such as `cow`. */
	label: string;
	/** Per-camera tracker ID that produced this sighting. */
	track: number;
	name: string;
	/**
	 * Who gave the name: `person`, a reader by its name, such as `ear-tag`, or an identity provider,
	 * such as `agrigate`.
	 */
	source: string;
	/** True when a person confirmed the detector's own guess rather than typing or picking a name. */
	confirmed: boolean;
	/** True when every saved crop was monochrome (e.g. night infrared), or null on older records. */
	monochrome: boolean | null;
}

const day = (seen: string) => seen.slice(0, 10);

function activeProvided(
	provided: Record<string, Given>,
	unnamed: Set<string>
): Record<string, Given> {
	return Object.fromEntries(Object.entries(provided).filter(([id]) => !unnamed.has(id)));
}

function effectiveNames(
	own: Record<string, string>,
	provided: Record<string, Given>
): Record<string, string> {
	const came = Object.entries(provided).map(([id, { name }]) => [id, name]);
	return { ...Object.fromEntries(came), ...own };
}

function compareNames(a: string, b: string): number {
	return a.localeCompare(b, undefined, { numeric: true });
}

/**
 * The detector's individuals folder (see the detector's architecture). The detector writes
 * sightings and provided.json, and removes discarded or expired unnamed sightings; this service
 * writes only names.json, whole, one change at a time.
 */
export class IndividualsFolder {
	readonly directory: string;
	#changes: Promise<unknown> = Promise.resolve();
	#seen = new Map<string, SightingSummary>();

	constructor(directory: string) {
		this.directory = directory;
	}

	get #names(): string {
		return path.join(this.directory, 'names.json');
	}

	#sighting(id: string): string {
		return path.join(this.directory, 'sightings', id);
	}

	async #provided(): Promise<Record<string, Given>> {
		const file = await readJson<ProvidedFile>(path.join(this.directory, 'provided.json'));
		return file?.names ?? {};
	}

	/** What the detector last wrote of how the naming at each place goes, per camera address. */
	async tallies(): Promise<PlacesFile['places']> {
		const file = await readJson<PlacesFile>(path.join(this.directory, 'places.json'));
		return file?.places ?? {};
	}

	/** Where the detector found that a place lets its individuals out, per camera address. */
	async foundExits(): Promise<Record<string, Record<string, [number, number]>>> {
		const file = await readJson<ExitsFile>(path.join(this.directory, 'exits.json'));
		return Object.fromEntries(
			Object.entries(file?.exits ?? {}).map(([source, places]) => [
				source,
				Object.fromEntries(
					Object.entries(places).flatMap(([place, { exit }]) => (exit ? [[place, exit]] : []))
				)
			])
		);
	}

	/** How many let-outs the detector has counted so far on cameras whose exit is not found yet. */
	async findingProgress(): Promise<Record<string, Record<string, number>>> {
		const file = await readJson<ExitsFile>(path.join(this.directory, 'exits.json'));
		return Object.fromEntries(
			Object.entries(file?.exits ?? {}).map(([source, places]) => [
				source,
				Object.fromEntries(
					Object.entries(places).flatMap(([place, { exit, windows }]) =>
						!exit && windows && windows > 0 ? [[place, windows]] : []
					)
				)
			])
		);
	}

	/** Live snapshot of recognised individuals per camera key, and where each was last seen. */
	async seen(): Promise<SeenSnapshot> {
		const file = await readJson<SeenFile>(path.join(this.directory, 'seen.json'));
		return {
			threshold: file?.threshold ?? null,
			gray: file?.gray ?? null,
			cameras: file?.cameras ?? {},
			last: file?.last ?? {},
			suspects: file?.suspects ?? [],
			quarantined: file?.quarantined ?? []
		};
	}

	async #latestForNames(
		wanted: Set<string>,
		own: Record<string, string>,
		provided: Record<string, Given>,
		discarded: Set<string>,
		excluded: Set<string>
	): Promise<Map<string, Sighting>> {
		const entries: [string, string][] = [
			...Object.entries(provided)
				.filter(
					([id, given]) =>
						!(id in own) && !discarded.has(id) && !excluded.has(id) && wanted.has(given.name)
				)
				.map(([id, given]): [string, string] => [id, given.name]),
			...Object.entries(own).filter(([, name]) => wanted.has(name))
		];
		const summaries = await Promise.all(entries.map(([id]) => this.#summary(id)));
		const latestId = new Map<string, { id: string; seen: string }>();
		summaries.forEach((summary, index) => {
			if (!summary) return;
			const [id, name] = entries[index];
			const current = latestId.get(name);
			if (!current || summary.seen > current.seen) latestId.set(name, { id, seen: summary.seen });
		});
		const pairs = [...latestId.entries()];
		const records = await Promise.all(pairs.map(([, { id }]) => this.#record(id)));
		const latest = new Map<string, Sighting>();
		records.forEach((record, index) => {
			if (record) latest.set(pairs[index][0], record);
		});
		return latest;
	}

	/**
	 * Per name the given readers read, how many sightings carry it and the newest of them; a name a
	 * person took off or changed is not theirs any more.
	 */
	async readNames(readers: string[]): Promise<Map<string, { count: number; latest: Sighting }>> {
		const { own, provided, discarded } = await this.#given();
		const counts = new Map<string, number>();
		for (const [id, given] of Object.entries(provided)) {
			if (id in own || discarded.has(id) || !readers.includes(given.by)) continue;
			counts.set(given.name, (counts.get(given.name) ?? 0) + 1);
		}
		const readOnly = Object.fromEntries(
			Object.entries(provided).filter(([, given]) => readers.includes(given.by))
		);
		const latest = await this.#latestForNames(
			new Set(counts.keys()),
			{},
			readOnly,
			new Set([...discarded, ...Object.keys(own)]),
			new Set()
		);
		return new Map(
			[...latest].map(([name, sighting]) => [
				name,
				{ count: counts.get(name) ?? 0, latest: sighting }
			])
		);
	}

	/**
	 * Suspect provider-named sightings still awaiting review, skipping any already named,
	 * unnamed, or discarded by a person, each paired with a reference sighting of the suggested
	 * individual when one exists.
	 */
	async pendingSuspects(
		suspects: SuspectSighting[],
		quarantined: string[] = []
	): Promise<SuspectAcross[]> {
		if (!suspects.length) return [];
		const { own, provided, discarded } = await this.#given();
		const active = suspects.filter(
			(item) => !(item.id in own) && item.id in provided && !discarded.has(item.id)
		);
		if (!active.length) return [];
		const excluded = new Set([
			...quarantined,
			...suspects.filter((item) => item.quarantined).map((item) => item.id)
		]);
		const wanted = new Set(active.map((item) => item.suggested));
		const [records, latest] = await Promise.all([
			Promise.all(active.map((item) => this.#record(item.id))),
			this.#latestForNames(wanted, own, provided, discarded, excluded)
		]);
		return active.flatMap((item, index) => {
			const record = records[index];
			if (!record) return [];
			return [
				{
					sighting: record,
					reference: latest.get(item.suggested) ?? null,
					given: item.given,
					suggested: item.suggested,
					quarantined: item.quarantined
				}
			];
		});
	}

	/**
	 * Take out what the detector kept of finding a place's exit on a camera, so that the detector,
	 * started again, finds it anew.
	 */
	async forgetExit(source: string, place: string): Promise<void> {
		const file = path.join(this.directory, 'exits.json');
		const kept = await readJson<ExitsFile>(file);
		if (!kept?.exits[source]?.[place]) return;
		delete kept.exits[source][place];
		await writeJson(file, kept);
	}

	/**
	 * What the detector kept of finding exits on a camera follows the camera to its new address,
	 * before the detector starts again there.
	 */
	async moveExits(from: string, to: string): Promise<void> {
		const file = path.join(this.directory, 'exits.json');
		const kept = await readJson<ExitsFile>(file);
		if (!kept?.exits[from]) return;
		kept.exits[to] = kept.exits[from];
		delete kept.exits[from];
		await writeJson(file, kept);
	}

	/**
	 * The names people gave, those sightings came with that no person took off, and the sightings
	 * a person threw away.
	 */
	async #given(): Promise<{
		own: Record<string, string>;
		confirmed: Set<string>;
		provided: Record<string, Given>;
		discarded: Set<string>;
	}> {
		const [file, provided] = await Promise.all([
			readJson<NamesFile>(this.#names),
			this.#provided()
		]);
		for (const id of file?.unnamed ?? []) delete provided[id];
		return {
			own: file?.names ?? {},
			confirmed: new Set(file?.confirmed),
			provided,
			discarded: new Set(file?.discarded)
		};
	}

	/**
	 * Every sighting's name: a person's own, or else the one it came with. And the sightings thrown
	 * away, which the detector may not have removed yet.
	 */
	async #readNames(): Promise<{ names: Record<string, string>; discarded: Set<string> }> {
		const { own, provided, discarded } = await this.#given();
		return { names: effectiveNames(own, provided), discarded };
	}

	/** Effective name per sighting ID (person override above provider/reader). */
	async sightingNames(): Promise<Record<string, string>> {
		return (await this.#readNames()).names;
	}

	/**
	 * Lookup of effective sighting names for filtering recordings: returns the assigned name when
	 * set, `null` when the sighting folder is discarded or missing, and `undefined` for a present
	 * unnamed sighting so callers can fall back to the name recorded with the event.
	 */
	async nameLookup(): Promise<(sighting: string) => string | null | undefined> {
		const [ids, { names, discarded }] = await Promise.all([this.#sightingIds(), this.#readNames()]);
		const present = new Set(ids);
		return (sighting: string) => {
			if (!present.has(sighting) || discarded.has(sighting)) return null;
			return Object.hasOwn(names, sighting) ? names[sighting] : undefined;
		};
	}

	/** Sorted distinct names currently assigned, without reading individual sighting folders. */
	async nameList(): Promise<string[]> {
		return [...new Set(Object.values(await this.sightingNames()))].sort(compareNames);
	}

	/** Counts of existing sighting folders: currently named versus unnamed (excluding pending). */
	async sightingCounts(): Promise<{ named: number; other: number }> {
		const [ids, { names }] = await Promise.all([this.#sightingIds(), this.#readNames()]);
		let named = 0;
		for (const id of ids) if (id in names) named++;
		return { named, other: ids.length - named };
	}

	/**
	 * Every named sighting as the detector saved it, with its name and who gave that: what a model
	 * is trained with. Unresolved provider-named sightings listed as quarantined (uncapped) or
	 * pending suspects in `seen.json` are left out until a person confirms or changes their name.
	 */
	async named(): Promise<NamedSighting[]> {
		const [{ own, confirmed, provided }, { suspects, quarantined }] = await Promise.all([
			this.#given(),
			this.seen()
		]);
		const flagged = new Set([...quarantined, ...suspects.map((item) => item.id)]);
		const ids = Object.keys({ ...provided, ...own }).filter((id) => id in own || !flagged.has(id));
		const named = await Promise.all(
			ids.map(async (id) => {
				const record = await readJson<
					Omit<NamedSighting, 'name' | 'source' | 'confirmed' | 'monochrome'> & {
						monochrome?: boolean | null;
					}
				>(path.join(this.#sighting(id), 'sighting.json'));
				const given = id in own ? { name: own[id], by: 'person' } : provided[id];
				return (
					record && {
						...record,
						id,
						name: given.name,
						source: given.by,
						confirmed: id in own ? confirmed.has(id) : Boolean(provided[id]?.confirmed),
						monochrome: record.monochrome ?? null
					}
				);
			})
		);
		return named.filter((item) => !!item);
	}

	async #summary(id: string): Promise<SightingSummary | null> {
		const cached = this.#seen.get(id);
		if (cached) return cached;
		const record = await readJson<{ seen: string; monochrome?: boolean | null }>(
			path.join(this.#sighting(id), 'sighting.json')
		);
		if (!record) return null;
		const summary: SightingSummary = {
			seen: record.seen,
			monochrome: record.monochrome ?? null
		};
		this.#seen.set(id, summary);
		return summary;
	}

	async #record(id: string): Promise<Sighting | null> {
		const [record, reads] = await Promise.all([
			readJson<Sighting & { monochrome?: boolean | null }>(
				path.join(this.#sighting(id), 'sighting.json')
			),
			readJson<ReadsFile>(path.join(this.#sighting(id), 'reads.json'))
		]);
		if (record && !this.#seen.has(id)) {
			this.#seen.set(id, { seen: record.seen, monochrome: record.monochrome ?? null });
		}
		return (
			record && {
				id,
				seen: record.seen,
				crops: record.crops,
				outlines: record.outlines ?? [],
				reads: Object.entries(reads?.readers ?? {}).flatMap(([reader, { name, box }]) =>
					name && box ? [{ reader, name, box }] : []
				)
			}
		);
	}

	async #records(ids: string[]): Promise<Sighting[]> {
		return (await Promise.all(ids.map((id) => this.#record(id)))).filter((item) => !!item);
	}

	async #sightingIds(): Promise<string[]> {
		try {
			return (await readdir(path.join(this.directory, 'sightings'))).filter((name) =>
				SIGHTING_ID.test(name)
			);
		} catch (error) {
			if (isMissingFile(error)) return [];
			throw error;
		}
	}

	async overview(): Promise<IndividualsOverview> {
		const [ids, { own, provided, discarded }] = await Promise.all([
			this.#sightingIds(),
			this.#given()
		]);
		const present = new Set(ids);
		for (const cachedId of this.#seen.keys())
			if (!present.has(cachedId)) this.#seen.delete(cachedId);
		const names = effectiveNames(own, provided);
		const unnamed = ids.filter((id) => !(id in names) && !discarded.has(id)).length;
		const namedIds = Object.keys(names).filter((id) => present.has(id));
		const summaries = await Promise.all(namedIds.map((id) => this.#summary(id)));
		const byName = new Map<string, { id: string; seen: string }[]>();
		const providedNames = new Set<string>();
		const allDays = new Set<string>();
		let hasColour = false;
		summaries.forEach((summary, index) => {
			if (!summary) return;
			const id = namedIds[index];
			const name = names[id];
			allDays.add(day(summary.seen));
			if (summary.monochrome !== true) hasColour = true;
			if (provided[id]?.name === name) providedNames.add(name);
			const group = byName.get(name);
			if (group) group.push({ id, seen: summary.seen });
			else byName.set(name, [{ id, seen: summary.seen }]);
		});
		const entries = [...byName.entries()].sort(([a], [b]) => compareNames(a, b));
		const individuals: NamedIndividual[] = await Promise.all(
			entries.map(async ([name, sightings]) => {
				sightings.sort((a, b) => b.seen.localeCompare(a.seen));
				return {
					name,
					ids: sightings.map((sighting) => sighting.id),
					shown: await this.#records(sightings.slice(0, PICTURES_SHOWN).map((s) => s.id)),
					days: new Set(sightings.map((sighting) => day(sighting.seen))).size,
					provided: providedNames.has(name)
				};
			})
		);
		return {
			unnamed,
			named: individuals,
			namedDays: allDays.size,
			hasColour
		};
	}

	/** One sighting and the name a person gave it, or null once it is gone. */
	async sighting(id: string): Promise<(Sighting & { name: string | null }) | null> {
		if (!SIGHTING_ID.test(id)) return null;
		const [record, { names }] = await Promise.all([this.#record(id), this.#readNames()]);
		return record && { ...record, name: names[id] ?? null };
	}

	#change<T>(
		update: (
			names: Record<string, string>,
			confirmed: Set<string>,
			unnamed: Set<string>,
			discarded: Set<string>,
			provided: Record<string, Given>,
			kept: Set<string>
		) => Promise<T>
	): Promise<T> {
		const change = this.#changes.then(async () => {
			const [file, provided, existing] = await Promise.all([
				readJson<NamesFile>(this.#names),
				this.#provided(),
				this.#sightingIds()
			]);
			const kept = new Set(existing);
			for (const cachedId of this.#seen.keys())
				if (!kept.has(cachedId)) this.#seen.delete(cachedId);
			const names = file?.names ?? {};
			const confirmed = new Set(file?.confirmed);
			const unnamed = new Set(file?.unnamed);
			const discarded = new Set(file?.discarded);
			const result = await update(names, confirmed, unnamed, discarded, provided, kept);
			// Only a sighting a provider named can have that name taken off.
			const off = [...unnamed].filter((id) => id in provided && !(id in names));
			const named = new Set([
				...Object.keys(names),
				...Object.keys(provided).filter((id) => !off.includes(id))
			]);
			await writeJson(this.#names, {
				version: 1,
				names,
				confirmed: [...confirmed],
				unnamed: off,
				// Only one without a name is thrown away, and it is listed until the detector removed it.
				discarded: [...discarded].filter((id) => kept.has(id) && !named.has(id))
			});
			return result;
		});
		this.#changes = change.catch(() => undefined);
		return change;
	}

	/**
	 * Gives sightings one name, reusing an existing spelling that differs only by case. `confirmed`
	 * says the name was a Yes to the detector's own guess, not typed or picked by the person.
	 */
	name(sightings: string[], name: string, confirmed = false): Promise<string> {
		return this.#change(async (names, yeses, unnamed, _discarded, provided, kept) => {
			const current = effectiveNames(names, activeProvided(provided, unnamed));
			const chosen = canonicalName(name, Object.values(current));
			for (const id of sightings) {
				if (!SIGHTING_ID.test(id) || !kept.has(id) || !(await this.#summary(id)))
					throw new SightingMissingError('A picture to name no longer exists. Reload the page.');
				names[id] = chosen;
				if (confirmed) yeses.add(id);
				else yeses.delete(id);
			}
			return chosen;
		});
	}

	/**
	 * Renames a manually named identity, or merges it into an existing identity (including one from
	 * an identity provider or reader). Refuses when any current sighting under `from` still carries
	 * a name from an identity provider or reader.
	 */
	rename(from: string, to: string): Promise<string> {
		return this.#change(async (names, _yeses, unnamed, discarded, provided) => {
			const liveProvided = activeProvided(provided, unnamed);
			const current = effectiveNames(names, liveProvided);
			const matches = Object.keys(current).filter(
				(id) => current[id] === from && !discarded.has(id)
			);
			if (!matches.length)
				throw new SightingMissingError('This identity no longer exists. Reload the page.');
			if (matches.some((id) => liveProvided[id]?.name === from))
				throw new IdentityProtectedError(
					'Names from an identity provider or reader cannot be renamed.'
				);
			const others = Object.values(current).filter((value) => value !== from);
			const target = canonicalName(to, others);
			if (target === from) return from;
			for (const id of matches) names[id] = target;
			return target;
		});
	}

	/** Takes the names off sightings, an identity provider's too; they wait to be named again. */
	unname(sightings: string[]): Promise<void> {
		return this.#change(async (names, yeses, unnamed) => {
			for (const id of sightings) {
				delete names[id];
				yeses.delete(id);
				unnamed.add(id);
			}
		});
	}

	/**
	 * Deletes a named individual, or all of them with `null`: every sighting under the name loses it
	 * and is thrown away, so the detector removes its pictures.
	 */
	remove(name: string | null): Promise<void> {
		return this.#change(async (names, yeses, unnamed, discarded, provided) => {
			const given = effectiveNames(names, activeProvided(provided, unnamed));
			for (const id of Object.keys(given).filter((id) => name === null || given[id] === name)) {
				delete names[id];
				yeses.delete(id);
				unnamed.add(id);
				discarded.add(id);
			}
		});
	}

	/** Where a sighting's picture is, for a picture name such as crop-1.jpg or read-ear-tag-found.jpg. */
	picture(sighting: string, picture: string): string | null {
		return SIGHTING_ID.test(sighting) && PICTURE.test(picture)
			? path.join(this.#sighting(sighting), picture)
			: null;
	}
}
