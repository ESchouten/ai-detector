import { createHash, createHmac, randomBytes } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { version } from '../version.ts';
import type { IndividualsFolder, NamedSighting } from './individuals-folder.ts';
import { isMissingFile, readJson, writeJson } from './json-file.ts';
import { zipDownload, type ZipEntry } from './zip-download.ts';

/** What tells this installation's exports from another's, and the key its names are turned into codes with. */
interface Sharing {
	installation: string;
	secret: string;
}

/** Made at the first export and kept with the sightings, so an individual keeps its code. */
async function sharing(folder: IndividualsFolder): Promise<Sharing> {
	const file = path.join(folder.directory, 'sharing.json');
	const saved = await readJson<Sharing>(file);
	if (saved?.installation && saved.secret) return saved;
	const made = {
		installation: randomBytes(4).toString('hex'),
		secret: randomBytes(32).toString('hex')
	};
	await writeJson(file, made);
	return made;
}

/**
 * The pictures of the named sightings and a manifest.json describing each picture and its
 * anonymised individual code. Names stay on this installation: an individual is
 * `<installation>-<code>`, the code being an HMAC of its name from this installation's key.
 */
async function* identityFiles(
	folder: IndividualsFolder,
	named: NamedSighting[],
	{ installation, secret }: Sharing
): AsyncGenerator<ZipEntry> {
	const code = (name: string) =>
		`${installation}-${createHmac('sha256', secret).update(`id:${name}`).digest('hex').slice(0, 16)}`;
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
			const name = `photos/${sighting.id}/crop-${crop}.jpg`;
			photos.push({
				key: `${installation}:${sighting.id}-${crop}`,
				individual: code(sighting.name),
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
		installation_id: installation,
		identity:
			"individual = installation_id + '-' + HMAC-SHA256(installation secret, 'id:' + name)[:16]; no names or numbers",
		photo_key: "installation_id + ':' + sighting id + '-' + picture; sha256 = hash of the jpg",
		label: 'the class the individual was tracked as; individual is the field for any class',
		source:
			'who gave the name: person, a reader by its name, such as ear-tag, or an identity provider, such as agrigate',
		track:
			'per-camera tracker ID (resets after a detector restart); group by (camera, track, date), and split by day for evaluation',
		confirmed: "true when a person answered Yes to the detector's own guess",
		monochrome:
			'true when every saved crop was monochrome (e.g. night infrared), or null if unrecorded',
		outline: 'the individual in the picture, as x, y points in its pixels',
		photos,
		individuals: [...new Set(photos.map((photo) => photo.individual))].sort()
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
		`AI-Detector-identities-${shared.installation}-${new Date().toISOString().slice(0, 10)}.zip`,
		identityFiles(folder, named, shared),
		request
	);
}
