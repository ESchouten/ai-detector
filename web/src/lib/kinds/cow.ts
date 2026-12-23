import type { Fact } from '../facts.ts';

/** What can be known of a cow. */
export function facts(): Fact[] {
	return [
		{ id: 'name', name: 'Name', type: 'text' },
		{ id: 'group', name: 'Group', type: 'text' },
		{ id: 'lactation', name: 'Lactation number', type: 'number' },
		{ id: 'calvingDate', name: 'Last calving', type: 'date' },
		{ id: 'daysInMilk', name: 'Since calving', type: 'number', unit: 'day' },
		{
			id: 'reproduction',
			name: 'Fertility',
			type: 'choice',
			choices: {
				open: 'Not pregnant',
				inseminated: 'Inseminated',
				pregnant: 'Pregnant',
				doNotBreed: 'Do not inseminate'
			}
		},
		{ id: 'daysSinceHeat', name: 'Since last heat', type: 'number', unit: 'day' },
		{ id: 'daysSinceInsemination', name: 'Since last insemination', type: 'number', unit: 'day' },
		{ id: 'inseminationsThisLactation', name: 'Inseminations this lactation', type: 'number' },
		{ id: 'expectedCalving', name: 'Expected to calve', type: 'date' },
		{ id: 'dryOffDate', name: 'Dry off', type: 'date' },
		{ id: 'birthDate', name: 'Born', type: 'date' },
		{ id: 'lifeNumber', name: 'Life number', type: 'text' }
	];
}
