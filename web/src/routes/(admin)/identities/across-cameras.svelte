<script lang="ts">
	import Pill from '$lib/components/pill.svelte';
	import { plural, recentMoment } from '$lib/format';
	import { isSeenFresh, type CameraSeenAcross } from '$lib/individuals';

	let {
		cameras,
		now,
		onSelectCamera
	}: {
		cameras: CameraSeenAcross[];
		now: number;
		onSelectCamera: (id: string) => void;
	} = $props();
</script>

<section class="flex flex-col gap-3" aria-labelledby="identities-across">
	<h2 id="identities-across" class="text-base font-semibold">Across cameras</h2>
	<ul class="panel divide-y">
		{#each cameras as entry (entry.id)}
			{@const fresh = isSeenFresh(entry.updated, now)}
			<li class="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-4 py-3">
				<div class="min-w-0">
					<button
						type="button"
						class="text-left text-sm font-medium hover:underline"
						onclick={() => onSelectCamera(entry.id)}
					>
						{entry.label}
					</button>
					{#if fresh && entry.sharedWith}
						<p class="text-xs text-muted-foreground">
							{#if entry.sharedWith.length}
								Shares a view with {entry.sharedWith.join(', ')}
							{:else}
								Looking for a shared view
							{/if}
						</p>
					{/if}
				</div>
				<div class="flex flex-wrap items-center justify-end gap-1.5">
					{#if !entry.updated}
						<span class="text-sm text-muted-foreground">Waiting for pictures</span>
					{:else if !fresh}
						<span class="text-sm text-muted-foreground">
							Last updated {recentMoment(entry.updated)}
						</span>
					{:else}
						{#each entry.individuals as individual (individual.name)}
							<Pill tone="neutral">{individual.name}</Pill>
						{/each}
						{#if entry.unnamed > 0}
							<span class="text-xs text-muted-foreground">
								{entry.individuals.length ? '+' : ''}{plural(entry.unnamed, [
									'# unnamed',
									'# unnamed'
								])}
							</span>
						{:else if !entry.individuals.length}
							<span class="text-sm text-muted-foreground">None seen</span>
						{/if}
					{/if}
				</div>
			</li>
		{/each}
	</ul>
</section>
