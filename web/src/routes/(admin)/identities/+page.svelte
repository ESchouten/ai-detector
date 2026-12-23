<script lang="ts">
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import { ScanFace, Settings2 } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Empty from '#lib/components/ui/empty/index.ts';
	import FilterChips from '#lib/components/filter-chips.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import { wordsFor, wordsForAll } from '#lib/kinds.ts';
	import { getIdentityPresets, getIndividualKinds } from '#lib/remote/identities.remote.ts';
	import KindIdentities from './kind-identities.svelte';

	const [kinds, { presets }] = $derived(
		await Promise.all([getIndividualKinds(), getIdentityPresets()])
	);
	const kind = $derived(
		kinds.find(({ id }) => id === page.url.searchParams.get('kind')) ?? kinds.at(0)
	);
	/** While nobody is followed, the words are for whom that can be turned on. */
	const words = $derived(
		kind
			? wordsFor(page.data.kinds, kind.id)
			: wordsForAll(
					page.data.kinds,
					presets.map(({ kind: id }) => ({ id }))
				)
	);
	const setup = $derived(resolve(kind ? `identities/setup?kind=${kind.id}` : 'identities/setup'));
</script>

<section class="page-narrow">
	<PageHeader title={kind?.followed ? words.title : 'Identities'} description={words.about}>
		{#snippet actions()}
			{#if kind?.followed}
				<Button href={setup} variant="outline">
					<Settings2 data-icon="inline-start" aria-hidden="true" />Change
				</Button>
			{/if}
		{/snippet}
	</PageHeader>

	{#if kinds.length > 1}
		<FilterChips
			label="Kind"
			required
			options={kinds.map(({ id, name }) => ({ value: id, label: name }))}
			value={kind?.id}
			onChange={(value) => goto(resolve(`identities?kind=${value}`))}
		/>
	{/if}
	{#if !kind?.followed}
		<Empty.Root class="border border-dashed">
			<Empty.Header>
				<Empty.Media variant="icon"><ScanFace aria-hidden="true" /></Empty.Media>
				<Empty.Title>Identities are off</Empty.Title>
				<Empty.Description>Nobody is followed or recognised.</Empty.Description>
			</Empty.Header>
			<Empty.Content>
				<Button href={setup}>{words.turnOn}</Button>
			</Empty.Content>
		</Empty.Root>
	{/if}
	{#if kind}
		{#key kind.id}
			<KindIdentities {kind} />
		{/key}
	{/if}
</section>
