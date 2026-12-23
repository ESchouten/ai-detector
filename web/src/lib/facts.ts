import { amount, calendarDate } from './format.ts';

/**
 * Something that can be known of an individual besides who it is. Its kind says which there are and
 * what they are called; a connected system says what they are of one individual.
 */
export type Fact = { id: string; name: string } & (
	| { type: 'number'; unit?: 'day' }
	/** Written as 2026-10-03. */
	| { type: 'date' }
	| { type: 'text' }
	/** One of a few, each with what it is called. */
	| { type: 'choice'; choices: Record<string, string> }
);

/** What is known of an individual, by the ID of each fact. */
export type Known = Record<string, string | number>;

/** What is known of an individual as people read it, in the order its kind has it. */
export function readable(facts: Fact[], known: Known): { name: string; text: string }[] {
	return facts.flatMap((fact) => {
		const value = known[fact.id];
		const text = value === undefined ? undefined : written(fact, value);
		return text ? [{ name: fact.name, text }] : [];
	});
}

function written(fact: Fact, value: string | number): string | undefined {
	switch (fact.type) {
		case 'number':
			return amount(Number(value), fact.unit);
		case 'date':
			return calendarDate(value);
		case 'choice':
			return fact.choices[value];
		case 'text':
			return String(value);
	}
}
