import { chmod, copyFile } from 'node:fs/promises';
import { normalizeConfig } from '../../configuration.ts';
import { DEFAULT_SCHEMA_URL, type Config } from '../../schema.ts';
import { UserError } from '../../user-error.ts';
import { keepOnlyNotes } from '../installation-notes.ts';
import { isMissingFile, readJson, writeJson } from '../json-file.ts';
import { webLog } from '../web-log.ts';
import { noteChanges } from './followed-presets.ts';
import { fromVersion10, isVersion10, type SavedFiles } from './version-1-0.ts';

export interface SettingsPaths {
	/** Everything a person sets, for the detector and for this application. */
	config: string;
	/** The notes about this installation; up to version 1.0 it held settings too. */
	app: string;
}

/**
 * The settings as they are kept on disk: config.json, and the snapshot of the last valid ones.
 * The settings store decides what is saved and when, one operation at a time.
 */
export class SettingsFiles {
	private readonly paths: SettingsPaths;
	private readonly snapshot: string;
	private remembered = '';

	constructor(paths: SettingsPaths) {
		this.paths = paths;
		this.snapshot = `${paths.config}.last-valid`;
	}

	/**
	 * The settings, checked, which become the snapshot to recover from. Those of version 1.0 are
	 * saved in the present form, and the files as they were are kept beside them.
	 */
	async load(): Promise<Config> {
		const { settings, old } = await this.saved();
		if (settings === undefined) {
			if (await readJson(this.snapshot))
				throw new UserError(
					'The settings file is missing. Restore the last valid settings to continue.'
				);
			return normalizeConfig({ $schema: DEFAULT_SCHEMA_URL, cameras: {}, detectors: {} });
		}
		let config: Config;
		try {
			config = noteChanges(normalizeConfig(settings), await this.before());
		} catch (error) {
			if (!(error instanceof UserError)) throw error;
			throw new UserError(`${this.paths.config}: ${error.message}`, { cause: error });
		}
		if (old) await this.upgrade(config);
		await this.remember(config);
		return config;
	}

	/**
	 * The settings as saved and in the present form, before anything of them is checked, and
	 * whether the files hold them as version 1.0 did. Without a file there are none.
	 */
	async saved(): Promise<{ settings: unknown; old: boolean }> {
		const files = { config: await this.read(this.paths.config), app: undefined } as SavedFiles;
		if (files.config === undefined || isVersion10(files))
			files.app = await this.read(this.paths.app);
		const old = isVersion10(files);
		return { settings: old ? fromVersion10(files) : files.config, old };
	}

	/** A file that is not JSON is reported by name, for whoever must act. */
	private async read(file: string): Promise<unknown> {
		try {
			return (await readJson<unknown>(file)) ?? undefined;
		} catch (cause) {
			if (!(cause instanceof SyntaxError)) throw cause;
			throw new UserError(`The settings file ${file} is damaged and cannot be read.`, {
				cause
			});
		}
	}

	private async upgrade(config: Config): Promise<void> {
		try {
			await this.setAside('version-1.0');
			await this.write(config);
			await keepOnlyNotes(this.paths.app);
		} catch (error) {
			// Read-only or full storage must not make valid settings unreadable.
			webLog.error('Could not save the settings in their new form', error);
		}
	}

	write(config: Config): Promise<void> {
		return writeJson(this.paths.config, config);
	}

	/** Keep valid settings as the snapshot to recover from. */
	async remember(config: Config): Promise<void> {
		const contents = JSON.stringify(config);
		if (contents === this.remembered) return;
		try {
			await writeJson(this.snapshot, config);
			this.remembered = contents;
		} catch (error) {
			// Read-only or full storage must not make valid settings unreadable.
			webLog.error('Could not save the settings recovery snapshot', error);
		}
	}

	/** The snapshot of the last valid settings, if there is one. A damaged snapshot is an error. */
	async lastValid(): Promise<Config | null> {
		const saved = await readJson<object>(this.snapshot);
		if (!saved) return null;
		// Up to version 1.0 it held the two files under their names.
		const files = { app: undefined, ...saved } as SavedFiles;
		return normalizeConfig('config' in saved ? fromVersion10(files) : saved);
	}

	/** The last valid settings, to tell what was changed in the file itself since. */
	private async before(): Promise<Config | null> {
		try {
			return await this.lastValid();
		} catch (error) {
			// They are only a help: a damaged snapshot must not make valid settings unreadable.
			webLog.warn('Could not read the settings recovery snapshot', error);
			return null;
		}
	}

	/** Copy the present files aside, with this ending, before they are replaced. */
	async setAside(reason: string): Promise<void> {
		for (const file of [this.paths.config, this.paths.app]) {
			try {
				await copyFile(file, `${file}.${reason}`);
				await chmod(`${file}.${reason}`, 0o600);
			} catch (error) {
				if (!isMissingFile(error)) throw error;
			}
		}
	}
}

/** The ending of a copy that is made for this reason, which can happen more than once. */
export function dated(reason: string): string {
	return `${new Date().toISOString().replaceAll(':', '-')}.${reason}`;
}
