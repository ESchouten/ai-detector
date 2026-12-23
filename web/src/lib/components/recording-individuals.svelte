<script lang="ts">
	import { page } from '$app/state';
	import type { LiveIdentity } from '#lib/generated/contract.ts';
	import type { Detection } from '#lib/detections.ts';
	import { wordsFor } from '#lib/kinds.ts';
	import { identityLabel } from '#lib/live-boxes.ts';
	import { getSighting } from '#lib/remote/identities.remote.ts';
	import LiveNaming from './live-naming.svelte';
	import SightingPicture from './sighting-picture.svelte';

	// Who a recording shows, each with a picture and a tap to say who it is.
	let { individuals }: { individuals: NonNullable<Detection['individuals']> } = $props();
	const sightings = $derived(
		await Promise.all(individuals.map(({ kind, sighting }) => getSighting({ kind, id: sighting })))
	);
	// Unnamed sightings referenced by a saved recording stay kept until the recording is removed or
	// the identity is deleted; once a folder is gone the recording only keeps metadata. A name given
	// since the recording counts.
	const shown = $derived(
		individuals.flatMap((individual, index) => {
			const sighting = sightings[index];
			if (!sighting) return [];
			const identity: LiveIdentity = {
				kind: sighting.kind,
				sighting: sighting.id,
				name: sighting.name ?? individual.name,
				candidates: individual.candidates
			};
			return [{ sighting, identity }];
		})
	);
	let naming = $state<LiveIdentity | null>(null);
</script>

{#if shown.length}
	<ul class="flex flex-wrap gap-2 px-5 pt-4">
		{#each shown as { sighting, identity } (sighting.id)}
			{const label = $derived(identityLabel(identity))}
			<li>
				<button
					type="button"
					class="flex cursor-pointer items-center gap-2 rounded-lg border bg-background p-1 pr-3 text-sm font-medium hover:bg-accent"
					onclick={() => (naming = identity)}
				>
					<span class="relative size-12 overflow-hidden rounded-md bg-media">
						<SightingPicture {sighting} loading="lazy" />
					</span>
					{label
						? wordsFor(page.data.kinds, identity.kind).called(label)
						: wordsFor(page.data.kinds, identity.kind).who}
				</button>
			</li>
		{/each}
	</ul>
{/if}
<LiveNaming bind:identity={naming} />
