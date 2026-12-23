import path from 'node:path';
import { ConfigurationError, normalizeConfig } from '../../configuration.ts';
import type { Config } from '../../schema.ts';
import { SettingsFiles } from '../configuration/settings-files.ts';
import { contains, exists, type ReferencedFile } from './files.ts';

/**
 * The settings of the installation in this folder, with the files of the folder that they name
 * and what a person should know. A file elsewhere stays where it is and is named in full.
 */
export async function readInstallation(
	folder: string
): Promise<{ config: Config; files: ReferencedFile[]; notes: string[] }> {
	const { settings } = await new SettingsFiles({
		config: path.join(folder, 'config.json'),
		app: path.join(folder, 'app.json')
	}).saved();
	if (settings === undefined)
		throw new ConfigurationError('Choose the old application folder containing config.json.');
	const config = normalizeConfig(settings);
	const files = new Map<string, ReferencedFile>();
	const notes = new Set<string>();

	async function moved(value: string, model: boolean): Promise<string> {
		if (/^([a-z][a-z\d+.-]*:\/\/|\d+$|~)/i.test(value)) return value;
		const file = path.resolve(folder, value);
		if (!(await exists(file))) {
			if (!model || path.basename(value) !== value)
				throw new ConfigurationError(
					`A local ${model ? 'model' : 'video'} file is missing: ${value}. Restore it before importing.`
				);
			// Standard YOLO model names can be downloaded by Ultralytics on first use.
			notes.add(
				`The model ${value} is not in the old folder. Ultralytics will try to download it when monitoring starts.`
			);
			return value;
		}
		if (!contains(folder, file)) return file;
		const relative = path.relative(folder, file);
		files.set(relative, { source: file, relative });
		// ONNX external tensors commonly accompany the model in this sibling file.
		const tensors = { source: `${file}.data`, relative: `${relative}.data` };
		if (model && (await exists(tensors.source))) files.set(tensors.relative, tensors);
		return relative;
	}
	async function move<Key extends string>(
		settings: { [key in Key]?: string | null } | null | undefined,
		key: Key,
		model = true
	): Promise<void> {
		const value = settings?.[key];
		if (value) settings[key] = await moved(value, model);
	}
	for (const camera of Object.values(config.cameras)) await move(camera, 'source', false);
	for (const { yolo, dino } of Object.values(config.detectors)) {
		await move(yolo, 'model');
		await move(dino, 'model');
	}
	for (const individuals of Object.values(config.individuals)) {
		await move(individuals, 'model');
		await move(individuals.pictures, 'model');
		for (const reader of Object.values(individuals.readers ?? {})) {
			await move(reader, 'finder');
			await move(reader, 'reader');
		}
	}
	return { config, files: [...files.values()], notes: [...notes] };
}
