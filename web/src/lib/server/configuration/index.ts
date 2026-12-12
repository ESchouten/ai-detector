import { APP_CONFIG_PATH, CONFIG_PATH } from '../application-paths.ts';
import { managedDetector } from '../detector-service.ts';
import { individuals } from '../individuals.ts';
import { rememberInstallationLanguage, requestedLanguage } from '../request-language.ts';
import { ConfigurationStore } from './store.ts';

export const configuration = new ConfigurationStore(
	{ config: CONFIG_PATH, app: APP_CONFIG_PATH },
	managedDetector,
	{ requested: requestedLanguage, saved: rememberInstallationLanguage },
	// What the detector found on a camera stays with it, as what is marked in the settings does.
	(from, to) => individuals.moveExits(from, to)
);
