<script lang="ts">
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';
	import { ScanFace, Settings2 } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Empty from '#lib/components/ui/empty/index.ts';
	import FilterChips from '#lib/components/filter-chips.svelte';
	import PageHeader from '#lib/components/page-header.svelte';
	import { getIndividualKinds } from '#lib/remote/identities.remote.ts';
	import KindIdentities from './kind-identities.svelte';

	const kinds = $derived(await getIndividualKinds());
	const kind = $derived(
		kinds.find(({ id }) => id === page.url.searchParams.get('kind')) ?? kinds.at(0)
	);
	const setup = $derived(resolve(kind ? `identities/setup?kind=${kind.id}` : 'identities/setup'));
</script>

<section class="page-narrow">
	<PageHeader
		title="Identities"
		description={kind?.recognised
			? 'Give an individual a name or number from the live picture, a recording, or an identity provider; alerts then name the identities they recognise.'
			: 'An individual that a camera follows gets a name or number, from you or from an identity provider, and its pictures are kept under it.'}
	>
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
				<Button href={setup}>Turn on identities</Button>
			</Empty.Content>
		</Empty.Root>
	{/if}
	{#if kind}
		{#key kind.id}
			<KindIdentities {kind} />
		{/key}
	{/if}
</section>
