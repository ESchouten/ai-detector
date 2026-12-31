import { mkdir, rename, stat } from 'node:fs/promises';
import path from 'node:path';
import type {
	Contract,
	ExitsFile,
	FloorMap,
	Given,
	KnownIndividual,
	NamesFile,
	NumbersFile,
	PlacesFile,
	SeenFile,
	SightingFile
} from '../generated/contract.ts';
import {
	canonicalName,
	type IndividualsOverview,
	type Sighting,
	type SightingRead
} from '../individuals.ts';
import { UserError } from '../user-error.ts';
import { checked, ContractError, readShared } from './contract.ts';
import type { IndividualNameLookup } from './archive.ts';
import { entriesOf, isMissingFile, writeJson } from './json-file.ts';
import { renumber, renumbering } from './renumbering.ts';
import { serialQueue } from './serial.ts';

/** How many pictures each named individual lists at first, and how many doubted names are asked about. */
const PICTURES_SHOWN = 12;
const SUSPECTS_SHOWN = 24;
const SIGHTING_ID = /^[a-f0-9]{32}$/;
const MAP_PICTURE = /^map-[a-z0-9][a-z0-9-]{0,31}\.webp$/;
const PICTURE = /^(crop-[1-9]\d*|read-[a-z][a-z0-9-]*-(picture|found))\.jpg$/;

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
	/** Who got another number: the names above are those since. */
	numbers: NumbersFile;
}

export interface NamedSighting extends SightingFile {
	kind: string;
	name: string;
	/** Who gave the name, as in `Given`. */
	source: string;
	/** True when a person confirmed the detector's own guess rather than typing or picking a name. */
	confirmed: boolean;
}

const compareNames = (a: string, b: string) => a.localeCompare(b, undefined, { numeric: true });
/** The local time of this computer, as a sighting has it. */
const localTime = (at = new Date()) =>
	new Date(at.getTime() - at.getTimezoneOffset() * 60_000).toISOString().slice(0, 19);
const days = (sightings: { seen: string }[]) =>
	new Set(sightings.map(({ seen }) => seen.slice(0, 10))).size;

/**
 * What is kept of one kind of individual (see the detector's architecture). The detector writes
 * sightings and provided.json, and removes discarded or expired unnamed sightings; this service
 * writes only names.json and numbers.json, whole, one change at a time, and exits.json when an exit
 * is to be found again.
 */
export class IndividualsFolder {
	readonly kind: string;
	readonly directory: string;
	readonly #enqueue = serialQueue();
	/** What is listed of every sighting: a sighting never changes, and there can be thousands. */
	#summaries = new Map<string, { shown: Sighting; monochrome: SightingFile['monochrome'] }>();

	constructor(directory: string, kind: string) {
		this.kind = kind;
		this.directory = path.join(directory, kind);
	}

	#file(...names: string[]): string {
		return path.join(this.directory, ...names);
	}

	/** A file that the detector writes. One it would not understand itself says nothing: it leaves
	 * that sighting out, or writes the file again. */
	async #written<
		Kind extends 'places' | 'exits' | 'maps' | 'seen' | 'sighting' | 'reads' | 'numbers'
	>(kind: Kind, ...names: string[]): Promise<Contract[Kind] | null> {
		try {
			return await readShared(kind, this.#file(...names));
		} catch (error) {
			if (error instanceof ContractError) return null;
			throw error;
		}
	}

	/** How the naming at each place goes. */
	async tallies(): Promise<PlacesFile['places']> {
		return (await this.#written('places', 'places.json'))?.places ?? {};
	}

	async exits(): Promise<ExitsFile['exits']> {
		return (await this.#written('exits', 'exits.json'))?.exits ?? {};
	}

	/** Has the detector, started again, find a place's exit on a camera anew. */
	async forgetExit(camera: string, place: string): Promise<void> {
		const exits = await this.exits();
		if (!exits[camera]?.[place]) return;
		delete exits[camera][place];
		await writeJson(this.#file('exits.json'), { version: 1, exits } satisfies ExitsFile);
	}

	/**
	 * The floors that cameras share, each with its picture and when the detector drew that. One
	 * whose picture is gone is left out: the detector draws it again.
	 */
	async maps(): Promise<(FloorMap & { kind: string; picture: string; drawn: number })[]> {
		const file = await this.#written('maps', 'maps.json');
		const maps = await Promise.all(
			Object.entries(file?.maps ?? {}).map(async ([name, map]) => {
				const picture = `map-${name}.webp`;
				try {
					return {
						...map,
						kind: this.kind,
						picture,
						drawn: (await stat(this.#file(picture))).mtimeMs
					};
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

	/** Who is on each camera, by its ID, and where each named individual was last seen. */
	async seen(): Promise<SeenFile> {
		return (await this.#written('seen', 'seen.json')) ?? checked('seen', {});
	}

	async #sightingIds(): Promise<Set<string>> {
		const names = (await entriesOf(this.#file('sightings'))).map(({ name }) => name);
		const ids = new Set(names.filter((name) => SIGHTING_ID.test(name)));
		for (const id of this.#summaries.keys()) if (!ids.has(id)) this.#summaries.delete(id);
		return ids;
	}

	#sighting(id: string): Promise<SightingFile | null> {
		return this.#written('sighting', 'sightings', id, 'sighting.json');
	}

	async #summary(id: string) {
		let summary = this.#summaries.get(id);
		if (!summary) {
			const file = await this.#sighting(id);
			if (!file) return null;
			// Lists show the first picture only, and an outline is most of what there is to send.
			const shown = this.#shown(file);
			shown.outlines = shown.outlines.slice(0, 1);
			summary = { shown, monochrome: file.monochrome };
			this.#summaries.set(id, summary);
		}
		return summary;
	}

	/** A sighting as pages show it, without what the detector keeps for itself. */
	#shown({ id, seen, crops, outlines }: SightingFile): Sighting {
		return {
			kind: this.kind,
			id,
			seen,
			crops,
			outlines: outlines.map((points) => points.join(' '))
		};
	}

	async #names(): Promise<Names> {
		const [file, kept, changed] = await Promise.all([
			readShared('names', this.#file('names.json')),
			readShared('provided', this.#file('provided.json')),
			this.#written('numbers', 'numbers.json')
		]);
		const own = file?.names ?? {};
		const provided = kept?.names ?? {};
		const numbers = changed ?? checked('numbers', {});
		renumber(numbers, own, provided);
		const confirmed = new Set(file?.confirmed);
		const unnamed = new Set(file?.unnamed);
		const given = new Map(Object.entries(provided).filter(([id]) => !unnamed.has(id)));
		for (const [id, name] of Object.entries(own))
			given.set(id, { name, by: 'person', confirmed: confirmed.has(id) });
		return {
			own,
			provided,
			given,
			confirmed,
			unnamed,
			discarded: new Set(file?.discarded),
			numbers
		};
	}

	/** The name of a sighting: `null` when it is gone, and `undefined` for one without a name. */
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
					return summary && { name, ...summary };
				})
		);
		const named = sightings.filter((item) => item !== null);
		const byName = Map.groupBy(named, ({ name }) => name);
		return {
			named: [...byName.entries()]
				.sort(([a], [b]) => compareNames(a, b))
				.map(([name, own]) => {
					const latest = own.map(({ shown }) => shown).sort((a, b) => b.seen.localeCompare(a.seen));
					return {
						name,
						ids: latest.map(({ id }) => id),
						shown: latest.slice(0, PICTURES_SHOWN),
						days: days(latest),
						provided: latest.some(
							({ id }) => provided[id]?.name === name && provided[id].by !== 'person'
						)
					};
				}),
			hasColour: named.some(({ monochrome }) => !monochrome)
		};
	}

	/** The doubted names that a person has not looked at yet, with the sightings they are of. */
	async suspects(doubted: SeenFile['suspects']) {
		const { own, given } = await this.#names();
		const pending = doubted.filter(({ id }) => given.has(id) && !(id in own));
		const found = await Promise.all(
			pending.slice(0, SUSPECTS_SHOWN).map(async ({ id, ...suspect }) => {
				const summary = await this.#summary(id);
				return summary && { ...suspect, sighting: summary.shown };
			})
		);
		return found.filter((item) => item !== null);
	}

	/**
	 * Every named sighting as the detector saved it, with its name and who gave that: what a model
	 * is trained with. Doubted names are left out until a person confirms or changes them. They
	 * are read one by one: the outlines of a large herd are more than memory holds.
	 */
	async *named(): AsyncGenerator<NamedSighting> {
		const [{ own, given }, { suspects }] = await Promise.all([this.#names(), this.seen()]);
		const doubted = new Set(suspects.map(({ id }) => id).filter((id) => !(id in own)));
		for (const [id, { name, by, confirmed }] of given) {
			const file = doubted.has(id) ? null : await this.#sighting(id);
			if (file) yield { ...file, kind: this.kind, name, source: by, confirmed };
		}
	}

	/** One sighting with its name and what was read on it, or null once it is gone. */
	async sighting(
		id: string
	): Promise<(Sighting & { name: string | null; reads: SightingRead[] }) | null> {
		if (!SIGHTING_ID.test(id)) return null;
		const [sighting, { given }, read] = await Promise.all([
			this.#sighting(id),
			this.#names(),
			this.#written('reads', 'sightings', id, 'reads.json')
		]);
		const reads = Object.entries(read?.readers ?? {}).flatMap(([reader, { name, box }]) =>
			name && box ? [{ reader, name, box }] : []
		);
		return sighting && { ...this.#shown(sighting), name: given.get(id)?.name ?? null, reads };
	}

	#change<T>(update: (names: Names, ids: Set<string>) => T): Promise<T> {
		return this.#enqueue(async () => {
			const [names, ids] = await Promise.all([this.#names(), this.#sightingIds()]);
			const result = update(names, ids);
			const { own, provided, confirmed, unnamed, discarded, numbers } = names;
			// The name that a person gives now is not one of before a change of numbers.
			const again = Object.entries(numbers.renumbered).filter(([id, { was }]) => own[id] === was);
			if (again.length) {
				for (const [id] of again) delete numbers.renumbered[id];
				await writeJson(this.#file('numbers.json'), numbers);
			}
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
	}

	/**
	 * Gives sightings one name, in the spelling other sightings have it when that differs only by
	 * case. `confirmed` says it was a Yes to the detector's own guess, not typed or picked.
	 */
	name(sightings: string[], name: string, confirmed = false): Promise<string> {
		return this.#change((names, ids) => {
			if (!sightings.every((id) => ids.has(id)))
				throw new UserError('A picture to name no longer exists. Reload the page.');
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

	/**
	 * Takes in whom an outside system knows now. An individual that got another number since, such as
	 * a heifer with her first collar, keeps the pictures under the one she had. Those under her new
	 * number are of whoever had it before her, and get the last day that was so behind it.
	 *
	 * Who had another number before this was first looked at is only known by what she wears: a name
	 * that nobody has now, and that one individual carries, was read from her.
	 */
	renumber(individuals: KnownIndividual[]): Promise<void> {
		return this.#enqueue(async () => {
			const [{ given, numbers }, ids] = await Promise.all([this.#names(), this.#sightingIds()]);
			const changes = renumbering(numbers, individuals);
			if (!changes) return;
			const last = numbers.checked ?? '';
			const renumbered = Object.fromEntries(
				Object.entries(numbers.renumbered).filter(([id]) => ids.has(id))
			);
			for (const [id, { name }] of given) {
				if (!ids.has(id)) continue;
				let since = changes.moved(name);
				const before = changes.takenOver(name);
				// What was seen since the last look may be of either.
				if (before && ((await this.#summary(id))?.shown.seen ?? last) < last) since = before;
				if (since === undefined || since === name) continue;
				const was = renumbered[id]?.now === name ? renumbered[id].was : name;
				if (was === since) delete renumbered[id];
				else renumbered[id] = { was, now: since };
			}
			await writeJson(this.#file('numbers.json'), {
				version: 1,
				checked: localTime(),
				known: changes.known,
				renumbered
			} satisfies NumbersFile);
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

/** What is kept of the individuals: a folder for each kind, which the detector writes. */
export class IndividualsFolders {
	readonly directory: string;
	#folders = new Map<string, IndividualsFolder>();

	constructor(directory: string) {
		this.directory = directory;
	}

	/** The folder of a kind, which need not be there yet. */
	of(kind: string): IndividualsFolder {
		const folder = this.#folders.get(kind) ?? new IndividualsFolder(this.directory, kind);
		this.#folders.set(kind, folder);
		return folder;
	}

	/** The folders that are there. */
	async all(): Promise<IndividualsFolder[]> {
		const entries = await entriesOf(this.directory);
		return entries.filter((entry) => entry.isDirectory()).map(({ name }) => this.of(name));
	}

	async *named(): AsyncGenerator<NamedSighting> {
		for (const folder of await this.all()) yield* folder.named();
	}

	/** Makes what test versions kept, before each kind had its folder, that of this kind. */
	async adopt(kind: string): Promise<void> {
		const names = (await entriesOf(this.directory)).map(({ name }) => name);
		if (!names.includes('sightings')) return;
		const { directory } = this.of(kind);
		await mkdir(directory, { recursive: true });
		// The sightings go last: as long as they are there, this is not finished.
		const others = names.filter((name) => name !== kind && name !== 'sightings');
		for (const name of [...others, 'sightings'])
			await rename(path.join(this.directory, name), path.join(directory, name));
	}

	/**
	 * The name of an individual of a recording, for filtering those: `null` when what was kept of it
	 * is gone, and `undefined` for one without a name, whose recording can still tell the name of
	 * then.
	 */
	async nameLookup(): Promise<IndividualNameLookup> {
		const lookups = new Map(
			await Promise.all(
				(await this.all()).map(async (folder) => [folder.kind, await folder.nameLookup()] as const)
			)
		);
		return ({ kind, sighting }) => {
			const nameOf = lookups.get(kind);
			return nameOf ? nameOf(sighting) : null;
		};
	}
}
