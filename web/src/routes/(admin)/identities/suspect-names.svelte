<script lang="ts">
	import { enhance } from '$app/forms';
	import { Button } from '$lib/components/ui/button';
	import SightingPicture from '$lib/components/sighting-picture.svelte';
	import { recentMoment } from '$lib/format';
	import type { SuspectAcross } from '$lib/individuals';
	import { getSeenAcross } from '$lib/remote/identities.remote';

	let { suspects }: { suspects: SuspectAcross[] } = $props();

	function refreshSeenAfter() {
		return async ({ update }: { update: () => Promise<void> }) => {
			await update();
			await getSeenAcross()
				.refresh()
				.catch(() => undefined);
		};
	}
</script>

<section class="flex flex-col gap-3" aria-labelledby="identities-suspects">
	<div class="flex flex-col gap-1">
		<h2 id="identities-suspects" class="text-base font-semibold">Check these names</h2>
		<p class="text-sm text-muted-foreground">These automatic names look like another individual.</p>
	</div>
	<ul class="flex flex-col gap-3">
		{#each suspects as suspect (suspect.sighting.id)}
			<li class="panel flex flex-col gap-3 p-4">
				<div class="flex flex-wrap items-start gap-3">
					<div class="flex flex-col gap-1">
						<div class="relative size-24 overflow-hidden rounded-lg bg-media">
							<SightingPicture sighting={suspect.sighting} loading="lazy" />
						</div>
						<span class="text-xs text-muted-foreground">{suspect.given}</span>
					</div>
					{#if suspect.reference}
						<div class="flex flex-col gap-1">
							<div class="relative size-24 overflow-hidden rounded-lg bg-media">
								<SightingPicture sighting={suspect.reference} loading="lazy" />
							</div>
							<span class="text-xs text-muted-foreground">{suspect.suggested}</span>
						</div>
					{/if}
					<div class="flex min-w-0 flex-1 basis-48 flex-col gap-1">
						<p class="text-sm font-medium">
							Named {suspect.given} automatically, looks like {suspect.suggested}.
						</p>
						<p class="text-xs text-muted-foreground">
							{recentMoment(suspect.sighting.seen)}
							{#if suspect.quarantined}
								· Held out of matching until checked.
							{/if}
						</p>
					</div>
				</div>
				<div class="flex flex-wrap gap-2">
					<form method="POST" action="?/name" use:enhance={refreshSeenAfter}>
						<input type="hidden" name="sighting" value={suspect.sighting.id} />
						<input type="hidden" name="name" value={suspect.suggested} />
						<Button type="submit" size="sm">Change to {suspect.suggested}</Button>
					</form>
					<form method="POST" action="?/name" use:enhance={refreshSeenAfter}>
						<input type="hidden" name="sighting" value={suspect.sighting.id} />
						<input type="hidden" name="name" value={suspect.given} />
						<Button type="submit" variant="outline" size="sm">Keep as {suspect.given}</Button>
					</form>
					<form method="POST" action="?/unname" use:enhance={refreshSeenAfter}>
						<input type="hidden" name="sighting" value={suspect.sighting.id} />
						<Button type="submit" variant="ghost" size="sm">Remove name</Button>
					</form>
				</div>
			</li>
		{/each}
	</ul>
</section>
