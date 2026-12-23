import type { Fact } from '../facts.ts';
import * as cow from './cow.ts';

/**
 * What the application knows of a kind of individual, by its ID in the settings. Every kind can be
 * followed; one that is not here only has nothing of its own.
 */
export const KINDS: Record<string, { facts(): Fact[] } | undefined> = { cow };
