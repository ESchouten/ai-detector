import { readdir } from 'node:fs/promises';
import path from 'node:path';
import {
	DAYS_WANTED,
	type IndividualsOverview,
	type NamedIndividual,
	type Sighting,
	type SightingGroup
} from '../individuals.ts';
import { isMissingFile, readJson, writeJson } from './json-file.ts';

/** How many groups the page lists, and pictures per group or name. */
const GROUPS_SHOWN = 24;
const PICTURES_SHOWN = 12;
const SIGHTING_ID = /^[a-f0-9]{32}$/;
const PICTURE = /^(crop-[1-9]\d*|tag-picture|tag-read)\.jpg$/;

interface NamesFile {
	version: 1;
	names: Record<string, string>;
	/** Sightings named by a Yes to the detector's guess; its threshold check never asks with them. */
	confirmed?: string[];
	/** Sightings a person took an identity provider's name off. */
	unnamed?: string[];
}

/** The names identity providers gave to sightings, which the detector writes. */
interface ProvidedFile {
	names: Record<string, string>;
}

/** What the detector's tag reader keeps in a sighting; only a number it suggests is shown. */
interface TagFile {
	number: string | null;
	box: [number, number, number, number] | null;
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
	name: string;
	source: 'person' | 'provider';
}

const day = (sighting: Sighting) => sighting.seen.slice(0, 10);

/**
 * The detector's individuals folder (see the detector's architecture). The detector writes
 * sightings, groups.json and provided.json; this service writes only names.json, whole, one
 * change at a time, and an export writes sharing.json once.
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

	async #provided(): Promise<Record<string, string>> {
		const file = await readJson<ProvidedFile>(path.join(this.directory, 'provided.json'));
		return file?.names ?? {};
	}

	/** Every sighting's name: a person's own, or else the one an identity provider gave it. */
	async #readNames(): Promise<Record<string, string>> {
		const [file, provided] = await Promise.all([
			readJson<NamesFile>(this.#names),
			this.#provided()
		]);
		for (const id of file?.unnamed ?? []) delete provided[id];
		return { ...provided, ...file?.names };
	}

	/**
	 * Every named sighting as the detector saved it, with its name and whether a person gave that
	 * or an identity provider: what a model is trained with.
	 */
	async named(): Promise<NamedSighting[]> {
		const [own, names] = await Promise.all([readJson<NamesFile>(this.#names), this.#readNames()]);
		const named = await Promise.all(
			Object.entries(names).map(async ([id, name]) => {
				const record = await readJson<Omit<NamedSighting, 'name' | 'source'>>(
					path.join(this.#sighting(id), 'sighting.json')
				);
				const source = id in (own?.names ?? {}) ? ('person' as const) : ('provider' as const);
				return record && { ...record, id, name, source };
			})
		);
		return named.filter((item) => !!item);
	}

	async #record(id: string): Promise<Sighting | null> {
		const [record, tag] = await Promise.all([
			readJson<Sighting>(path.join(this.#sighting(id), 'sighting.json')),
			readJson<TagFile>(path.join(this.#sighting(id), 'tag.json'))
		]);
		return (
			record && {
				id,
				seen: record.seen,
				crops: record.crops,
				outlines: record.outlines ?? [],
				tag: tag?.number && tag.box ? { number: tag.number, box: tag.box } : null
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

	/** Each named individual with its sightings, latest first, and when its named sightings were seen. */
	async #individuals(names: Record<string, string>) {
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
		return { individuals, days: new Set(named.map(day)).size };
	}

	/** The named individuals alone, as the Recordings page lists them. */
	async individuals(): Promise<NamedIndividual[]> {
		return (await this.#individuals(await this.#readNames())).individuals;
	}

	async overview(): Promise<IndividualsOverview> {
		const [ids, names] = await Promise.all([this.#sightingIds(), this.#readNames()]);
		const unnamed = new Set(ids.filter((id) => !(id in names)));
		const { individuals, days } = await this.#individuals(names);
		const { groups, moreGroups } = await this.#groups(
			unnamed,
			new Map(individuals.map((individual) => [individual.name, individual]))
		);
		return {
			groups,
			moreGroups,
			unnamed: unnamed.size,
			named: individuals,
			namedDays: days
		};
	}

	/** One sighting and the name a person gave it, or null once it is gone. */
	async sighting(id: string): Promise<(Sighting & { name: string | null }) | null> {
		if (!SIGHTING_ID.test(id)) return null;
		const [record, names] = await Promise.all([this.#record(id), this.#readNames()]);
		return record && { ...record, name: names[id] ?? null };
	}

	#change(
		update: (
			names: Record<string, string>,
			confirmed: Set<string>,
			unnamed: Set<string>
		) => Promise<void>
	): Promise<void> {
		const change = this.#changes.then(async () => {
			const [file, provided] = await Promise.all([
				readJson<NamesFile>(this.#names),
				this.#provided()
			]);
			const names = file?.names ?? {};
			const confirmed = new Set(file?.confirmed);
			const unnamed = new Set(file?.unnamed);
			await update(names, confirmed, unnamed);
			await writeJson(this.#names, {
				version: 1,
				names,
				confirmed: [...confirmed],
				// Only a sighting a provider named can have that name taken off.
				unnamed: [...unnamed].filter((id) => id in provided && !(id in names))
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

	/** Where a sighting's picture is, for a picture name such as crop-1.jpg or tag-read.jpg. */
	picture(sighting: string, picture: string): string | null {
		return SIGHTING_ID.test(sighting) && PICTURE.test(picture)
			? path.join(this.#sighting(sighting), picture)
			: null;
	}
}
