import { fileURLToPath } from 'node:url';
import { kindFromFile, loadPresets } from '../../src/lib/server/configuration/preset-files.ts';
import { rememberKinds } from '../../src/lib/server/kinds.ts';

/** The kinds that come with the application, which it knows once this module is loaded. */
export const kinds = await loadPresets(
	fileURLToPath(new URL('../../../config/kind/', import.meta.url)),
	kindFromFile
);
rememberKinds(kinds);
