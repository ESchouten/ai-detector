import { isDeepStrictEqual } from 'node:util';
import * as v from 'valibot';
import { notedCamera } from './configuration/version-1-0.ts';
import { readJson, writeJson } from './json-file.ts';
import { serialQueue } from './serial.ts';
import { webLog } from './web-log.ts';

const pairedDevice = v.object({
	id: v.string(),
	name: v.string(),
	hash: v.string(),
	created: v.number(),
	expires: v.number()
});
/** A device that may open the dashboard. */
export type PairedDevice = v.InferOutput<typeof pairedDevice>;

/** A note that cannot be read is no note at all. */
const optional = <T>(schema: v.GenericSchema<unknown, T>) =>
	v.fallback(v.optional(schema), undefined);

/**
 * What app.json notes about this installation. Everything a person sets is in config.json; these
 * stay with this computer, so a backup, an import and a recovery leave them alone.
 */
const notesSchema = v.object({
	/** Whether monitoring resumes when the application starts. */
	monitoring: optional(v.boolean()),
	/** The cameras people were warned about, by ID, and since when each is not watched. */
	outages: optional(v.record(v.string(), v.pipe(v.string(), v.isoTimestamp()))),
	/** Where the desktop dashboard moved when another program had its port. */
	port: optional(v.number()),
	devices: optional(v.array(pairedDevice))
});
type Notes = v.InferOutput<typeof notesSchema>;

async function readNotes(file: string): Promise<{ saved: object | null; notes: Notes }> {
	const saved = await readJson<object>(file).catch((error) => {
		if (!(error instanceof SyntaxError)) throw error;
		webLog.warn('app.json is damaged. Connect remote browsers again.', error);
		return null;
	});
	return { saved, notes: v.parse(v.fallback(notesSchema, {}), saved) };
}

export async function installationNotes(file: string): Promise<Notes> {
	return (await readNotes(file)).notes;
}

/** One replacement of the file at a time: the settings, the detector and pairing all make notes. */
const enqueue = serialQueue();

function note<Key extends keyof Notes>(
	file: string,
	key: Key,
	change: (value: Notes[Key]) => Notes[Key]
): Promise<void> {
	return enqueue(async () => {
		const { saved, notes } = await readNotes(file);
		const value = change(notes[key]);
		// Nothing to change; in particular, a new installation gets no file for "off".
		if (isDeepStrictEqual(value, notes[key])) return;
		// Settings of version 1.0 that could not be read yet are still beside the notes.
		await writeJson(file, { ...saved, [key]: value });
	});
}

export function setMonitoringEnabled(file: string, enabled: boolean): Promise<void> {
	return note(file, 'monitoring', () => enabled || undefined);
}

/** Each camera people were warned about, with the moment it was last watched. */
export function noteOutages(file: string, outages: Record<string, string>): Promise<void> {
	return note(file, 'outages', () => (Object.keys(outages).length ? outages : undefined));
}

export function updateDevices(
	file: string,
	change: (devices: PairedDevice[]) => PairedDevice[]
): Promise<void> {
	return note(file, 'devices', (devices) => change(devices ?? []));
}

/** Leaves only the notes in the file, which held settings too up to version 1.0. */
export function keepOnlyNotes(file: string): Promise<void> {
	return enqueue(async () => {
		const { outages, ...notes } = await installationNotes(file);
		const noted = Object.entries(outages ?? {}).map(([id, since]) => [notedCamera(id), since]);
		await writeJson(file, {
			...notes,
			...(noted.length && { outages: Object.fromEntries(noted) })
		});
	});
}
