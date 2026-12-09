import { createHash, createHmac, randomBytes } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { version } from '../version.ts';
import type { IndividualsFolder, NamedSighting } from './individuals-folder.ts';
import { isMissingFile, readJson, writeJson } from './json-file.ts';
import { zipDownload, type ZipEntry } from './zip-download.ts';

/** What tells this farm's exports from another's, and the key its names are turned into codes with. */
interface Sharing {
	farm: string;
	secret: string;
}

/** Made at the first export and kept with the sightings, so an individual keeps its code. */
async function sharing(folder: IndividualsFolder): Promise<Sharing> {
	const file = path.join(folder.directory, 'sharing.json');
	const saved = await readJson<Sharing>(file);
	if (saved) return saved;
	const made = { farm: randomBytes(4).toString('hex'), secret: randomBytes(32).toString('hex') };
	await writeJson(file, made);
	return made;
}

/**
 * The pictures of the named sightings and a manifest.json that says who is on each, as the
 * exports of KoeHerkenning Open do, so its `samenvoegen.py` merges the ZIPs of several farms
 * without doubles. Names stay on the farm: an individual is `<farm>-<code>`, the code being an
 * HMAC of its name that only this installation's key gives.
 */
async function* identityFiles(
	folder: IndividualsFolder,
	named: NamedSighting[],
	{ farm, secret }: Sharing
): AsyncGenerator<ZipEntry> {
	const code = (name: string) =>
		`${farm}-${createHmac('sha256', secret).update(`nr:${name}`).digest('hex').slice(0, 16)}`;
	const photos = [];
	for (const sighting of named) {
		for (let crop = 1; crop <= sighting.crops; crop++) {
			const file = folder.picture(sighting.id, `crop-${crop}.jpg`)!;
			let sha256: string;
			try {
				sha256 = createHash('sha256')
					.update(await readFile(file))
					.digest('hex');
			} catch (error) {
				// The detector removed the sighting meanwhile.
				if (isMissingFile(error)) continue;
				throw error;
			}
			const name = `foto/${sighting.id}/crop-${crop}.jpg`;
			photos.push({
				key: `${farm}:${sighting.id}-${crop}`,
				cow: code(sighting.name),
				label: sighting.label,
				t: new Date(sighting.seen).getTime() / 1000,
				camera: sighting.camera,
				track: sighting.track,
				source: sighting.source,
				confirmed: sighting.confirmed,
				monochrome: sighting.monochrome,
				visit: sighting.id,
				file: name,
				sha256,
				outline: sighting.outlines[crop - 1] ?? []
			});
			yield { name, file };
		}
	}
	const manifest = {
		app: 'AI Detector',
		version,
		created: new Date().toISOString(),
		farm_id: farm,
		parts: 1,
		part: 1,
		identity:
			"cow = farm_id + '-' + HMAC-SHA256(farm secret, 'nr:' + name)[:16]; no names or numbers",
		photo_key: "farm_id + ':' + sighting id + '-' + picture; sha256 = hash of the jpg",
		label: 'the class the individual was tracked as; cow is the field for any class',
		source:
			'who gave the name: person, a reader by its name, such as ear-tag, or an identity provider, such as agrigate',
		track:
			'per-camera tracker ID (resets after a detector restart); group by (camera, track, date), and split by day for evaluation',
		confirmed: "true when a person answered Yes to the detector's own guess",
		monochrome:
			'true when every saved crop was monochrome (e.g. night infrared), or null if unrecorded',
		outline: 'the individual in the picture, as x, y points in its pixels',
		photos,
		cows: [...new Set(photos.map((photo) => photo.cow))].sort()
	};
	yield { name: 'manifest.json', content: JSON.stringify(manifest, null, 1) };
}

export async function exportIdentities(
	folder: IndividualsFolder,
	request: Request
): Promise<Response> {
	const named = await folder.named();
	if (!named.length) return new Response('No identities named yet.', { status: 404 });
	const shared = await sharing(folder);
	return zipDownload(
		`AI-Detector-identities-${shared.farm}-${new Date().toISOString().slice(0, 10)}.zip`,
		identityFiles(folder, named, shared),
		request
	);
}
