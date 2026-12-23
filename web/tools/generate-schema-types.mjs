import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { compile } from 'json-schema-to-typescript';
import { resolveConfig } from 'prettier';

const { values } = parseArgs({ options: { check: { type: 'boolean', default: false } } });
const directory = new URL('../src/lib/generated/', import.meta.url);

/** What a file of the contract leaves out is filled in as it is read: see `contract.ts`. */
const FILLED_IN = new Set(['contract']);

/** Pydantic's schemas in the words that the generator turns into plain types: without a title per
 * property, which it would make a type of, and with tuples as before JSON Schema 2020-12. */
function prepared(schema, filledIn) {
	return JSON.parse(schema, (_key, value) => {
		if (value?.prefixItems) return { ...value, items: value.prefixItems };
		if (value?.patternProperties)
			return {
				...value,
				additionalProperties: Object.values(value.patternProperties)[0],
				patternProperties: undefined
			};
		if (!value?.properties) return value;
		const properties = Object.entries(value.properties);
		return {
			...value,
			properties: Object.fromEntries(
				properties.map(([name, own]) => [name, { ...own, title: undefined }])
			),
			required: properties
				.filter(([name, own]) => value.required?.includes(name) || (filledIn && 'default' in own))
				.map(([name]) => name)
		};
	});
}

for (const name of ['config', 'contract']) {
	const source = new URL(`../../config/${name}.schema.json`, import.meta.url);
	const output = new URL(`${name}.d.ts`, directory);
	const schema = prepared(await readFile(source, 'utf8'), FILLED_IN.has(name));
	const content = await compile(schema, schema.title, {
		additionalProperties: false,
		bannerComment: `/** Generated from config/${name}.schema.json. Run pnpm schema:generate; do not edit. */`,
		style: await resolveConfig(fileURLToPath(output))
	});
	if (values.check) {
		const current = await readFile(output, 'utf8');
		if (current !== content) {
			console.error(`${name}.d.ts is out of date. Run pnpm schema:generate.`);
			process.exitCode = 1;
		}
	} else {
		await writeFile(output, content);
	}
}
