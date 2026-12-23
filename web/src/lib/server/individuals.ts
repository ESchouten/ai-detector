import path from 'node:path';
import { DATA_DIRECTORY } from './application-paths.ts';
import { IndividualsFolders } from './individuals-folder.ts';

export const individuals = new IndividualsFolders(path.join(DATA_DIRECTORY, 'individuals'));
