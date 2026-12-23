<script lang="ts">
	import { page } from '$app/state';
	import { resolve } from '$app/paths';
	import { ScanFace } from '@lucide/svelte';
	import { Button } from '#lib/components/ui/button/index.ts';
	import * as Empty from '#lib/components/ui/empty/index.ts';
	import SightingPicture from '#lib/components/sighting-picture.svelte';
	import { plural } from '#lib/format.ts';
	import { wordsFor, wordsForAll } from '#lib/kinds.ts';
	import { getIdentityOverview, getIndividualKinds } from '#lib/remote/identities.remote.ts';

	// What an export of the identities holds: the latest pictures of each named one.
	const kinds = $derived(await getIndividualKinds());
	const overviews = $derived(await Promise.all(kinds.map(({ id }) => getIdentityOverview(id))));
	const identities = $derived(
		overviews.flatMap(({ named }, index) => named.map((one) => ({ ...one, kind: kinds[index].id })))
	);
</script>

{#if identities.length}
	<div class="flex flex-col gap-9">
		{#each identities as identity (identity.kind + identity.name)}
			<section
				class="flex flex-col gap-3.5"
				aria-label={wordsFor(page.data.kinds, identity.kind).called(identity.name)}
			>
				<div class="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
					<h2 class="flex flex-wrap items-baseline gap-x-2 text-sm font-semibold">
						{wordsFor(page.data.kinds, identity.kind).called(identity.name)}
						<span class="flex gap-x-1 font-normal text-muted-foreground">
							<span>{plural(identity.ids.length, ['# sighting', '# sightings'])}</span>
							<span>·</span>
							<span>{plural(identity.days, ['# day', '# days'])}</span>
						</span>
					</h2>
					<a
						href={resolve(
							`detections?individual=${encodeURIComponent(identity.name)}&kind=${identity.kind}`
						)}
						class="text-sm font-medium text-muted-foreground underline underline-offset-4 hover:text-foreground"
					>
						Recordings
					</a>
				</div>
				<ul class="flex flex-wrap gap-2">
					{#each identity.shown as sighting (sighting.id)}
						<li class="relative size-24 overflow-hidden rounded-lg bg-media">
							<SightingPicture {sighting} loading="lazy" />
						</li>
					{/each}
				</ul>
			</section>
		{/each}
	</div>
{:else}
	<Empty.Root class="border border-dashed">
		<Empty.Header>
			<Empty.Media variant="icon"><ScanFace aria-hidden="true" /></Empty.Media>
			<Empty.Title>{wordsForAll(page.data.kinds, kinds).noneNamed}</Empty.Title>
		</Empty.Header>
		<Empty.Content>
			<Button variant="outline" href={resolve('identities')}>
				{wordsForAll(page.data.kinds, kinds).title}
			</Button>
		</Empty.Content>
	</Empty.Root>
{/if}
