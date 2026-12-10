import { readdir, stat } from 'node:fs/promises';
import path from 'node:path';
import {
	DAYS_WANTED,
	type BarnSuspect,
	type IndividualsOverview,
	type NamedIndividual,
	type PlaceTally,
	type SeenSnapshot,
	type Sighting,
	type SightingGroup,
	type SuspectSighting
} from '../individuals.ts';
import { isMissingFile, readJson, writeJson } from './json-file.ts';

/** How many groups the page lists, and pictures per group or name. */
const GROUPS_SHOWN = 24;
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

interface GroupsFile {
	version: 1;
	model: string;
	groups: { sightings: string[]; suggestions: { name: string; score: number }[] }[];
}

export class SightingMissingError extends Error {}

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

const day = (sighting: Sighting) => sighting.seen.slice(0, 10);

/** Whether a local ONNX model file exists (resolved against `directory` when relative). */
export async function localModelExists(model: string, directory: string): Promise<boolean> {
	return stat(path.resolve(directory, model))
		.then((info) => info.isFile())
		.catch(() => false);
}

/**
 * The detector's individuals folder (see the detector's architecture). The detector writes
 * sightings, groups.json and provided.json, and removes sightings; this service writes only
 * names.json, whole, one change at a time, and an export writes sharing.json once.
 */
export class IndividualsFolder {
	readonly directory: string;
	#changes: Promise<unknown> = Promise.resolve();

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
		const records = await Promise.all(entries.map(([id]) => this.#record(id)));
		const latest = new Map<string, Sighting>();
		records.forEach((record, index) => {
			if (!record) return;
			const name = entries[index][1];
			const current = latest.get(name);
			if (!current || record.seen > current.seen) latest.set(name, record);
		});
		return latest;
	}

	/**
	 * Suspect provider-named sightings still awaiting review, skipping any already named,
	 * unnamed, or discarded by a person, each paired with a reference sighting of the suggested
	 * individual when one exists.
	 */
	async pendingSuspects(
		suspects: SuspectSighting[],
		quarantined: string[] = []
	): Promise<BarnSuspect[]> {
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
		const came = Object.entries(provided).map(([id, { name }]) => [id, name]);
		return { names: { ...Object.fromEntries(came), ...own }, discarded };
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
						confirmed: id in own && confirmed.has(id),
						monochrome: record.monochrome ?? null
					}
				);
			})
		);
		return named.filter((item) => !!item);
	}

	async #record(id: string): Promise<Sighting | null> {
		const [record, reads] = await Promise.all([
			readJson<Sighting>(path.join(this.#sighting(id), 'sighting.json')),
			readJson<ReadsFile>(path.join(this.#sighting(id), 'reads.json'))
		]);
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

	/**
	 * Look-alike unnamed sightings, then any the detector has not grouped, newest first. Groups that
	 * look like an individual named on few days come before the others: naming those helps most.
	 */
	async #groups(unnamed: Set<string>, named: Map<string, NamedIndividual>) {
		const file = await readJson<GroupsFile>(path.join(this.directory, 'groups.json'));
		const first = (group: { suggestions: string[] }) => named.get(group.suggestions[0] ?? '');
		const few = (group: { suggestions: string[] }) =>
			(first(group)?.days ?? DAYS_WANTED) < DAYS_WANTED;
		const grouped = (file?.groups ?? [])
			.map((group) => ({
				ids: group.sightings.filter((id) => unnamed.has(id)),
				suggestions: group.suggestions.map((item) => item.name).filter((name) => name)
			}))
			.filter((group) => group.ids.length)
			.sort((a, b) => +few(b) - +few(a));
		const listed = new Set(grouped.flatMap((group) => group.ids));
		const alone = (await this.#records([...unnamed].filter((id) => !listed.has(id))))
			.sort((a, b) => b.seen.localeCompare(a.seen))
			.map((sighting) => ({ ids: [sighting.id], suggestions: [] as string[] }));
		const all = [...grouped, ...alone];
		const groups: SightingGroup[] = await Promise.all(
			all.slice(0, GROUPS_SHOWN).map(async (group) => ({
				...group,
				shown: await this.#records(group.ids.slice(0, PICTURES_SHOWN)),
				reference: first(group)?.shown[0] ?? null
			}))
		);
		return { groups, moreGroups: Math.max(0, all.length - GROUPS_SHOWN) };
	}

	async overview(): Promise<IndividualsOverview> {
		const [ids, { names, discarded }] = await Promise.all([this.#sightingIds(), this.#readNames()]);
		const unnamed = new Set(ids.filter((id) => !(id in names) && !discarded.has(id)));
		const named = await this.#records(Object.keys(names));
		const byName = new Map<string, Sighting[]>();
		for (const sighting of named.sort((a, b) => b.seen.localeCompare(a.seen)))
			byName.set(names[sighting.id], [...(byName.get(names[sighting.id]) ?? []), sighting]);
		const individuals: NamedIndividual[] = [...byName]
			.map(([name, sightings]) => ({
				name,
				ids: sightings.map((sighting) => sighting.id),
				shown: sightings.slice(0, PICTURES_SHOWN),
				days: new Set(sightings.map(day)).size
			}))
			.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
		const { groups, moreGroups } = await this.#groups(
			unnamed,
			new Map(individuals.map((individual) => [individual.name, individual]))
		);
		return {
			groups,
			moreGroups,
			unnamed: unnamed.size,
			named: individuals,
			namedDays: new Set(named.map(day)).size
		};
	}

	/** One sighting and the name a person gave it, or null once it is gone. */
	async sighting(id: string): Promise<(Sighting & { name: string | null }) | null> {
		if (!SIGHTING_ID.test(id)) return null;
		const [record, { names }] = await Promise.all([this.#record(id), this.#readNames()]);
		return record && { ...record, name: names[id] ?? null };
	}

	#change(
		update: (
			names: Record<string, string>,
			confirmed: Set<string>,
			unnamed: Set<string>,
			discarded: Set<string>
		) => Promise<void>
	): Promise<void> {
		const change = this.#changes.then(async () => {
			const [file, provided, existing] = await Promise.all([
				readJson<NamesFile>(this.#names),
				this.#provided(),
				this.#sightingIds()
			]);
			const names = file?.names ?? {};
			const confirmed = new Set(file?.confirmed);
			const unnamed = new Set(file?.unnamed);
			const discarded = new Set(file?.discarded);
			await update(names, confirmed, unnamed, discarded);
			// Only a sighting a provider named can have that name taken off.
			const off = [...unnamed].filter((id) => id in provided && !(id in names));
			const named = new Set([
				...Object.keys(names),
				...Object.keys(provided).filter((id) => !off.includes(id))
			]);
			const kept = new Set(existing);
			await writeJson(this.#names, {
				version: 1,
				names,
				confirmed: [...confirmed],
				unnamed: off,
				// Only one without a name is thrown away, and it is listed until the detector removed it.
				discarded: [...discarded].filter((id) => kept.has(id) && !named.has(id))
			});
		});
		this.#changes = change.catch(() => undefined);
		return change;
	}

	/**
	 * Gives sightings one name; a name already given is the same individual. `confirmed` says the
	 * name was a Yes to the detector's own guess, not typed or picked by the person.
	 */
	name(sightings: string[], name: string, confirmed = false): Promise<void> {
		return this.#change(async (names, yeses) => {
			for (const id of sightings) {
				if (!SIGHTING_ID.test(id) || !(await this.#record(id)))
					throw new SightingMissingError('A picture to name no longer exists. Reload the page.');
				names[id] = name;
				if (confirmed) yeses.add(id);
				else yeses.delete(id);
			}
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

	/** Throws sightings without a name away: they are listed no more, and the detector removes them. */
	discard(sightings: string[]): Promise<void> {
		return this.#change(async (_names, _yeses, _unnamed, discarded) => {
			for (const id of sightings) discarded.add(id);
		});
	}

	/**
	 * Deletes a named individual, or all of them with `null`: every sighting under the name loses it
	 * and is thrown away, so the detector removes its pictures.
	 */
	remove(name: string | null): Promise<void> {
		return this.#change(async (names, yeses, unnamed, discarded) => {
			const { names: given } = await this.#readNames();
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
