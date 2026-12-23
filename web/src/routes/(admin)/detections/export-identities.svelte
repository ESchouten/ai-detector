<script lang="ts">
	import { resolve } from '$app/paths';
	import { Download } from '@lucide/svelte';
	import { Button, buttonVariants } from '#lib/components/ui/button/index.ts';
	import * as Dialog from '#lib/components/ui/dialog/index.ts';
	import { plural } from '#lib/format.ts';
	import { getIdentityExportCount } from '#lib/remote/identities.remote.ts';

	// The page's Export button while it lists the identities and not a category's recordings.
	let open = $state(false);
	const total = $derived(open ? getIdentityExportCount().current : undefined);
</script>

<Dialog.Root bind:open>
	<Dialog.Trigger class={buttonVariants({ variant: 'outline' })}>
		<Download data-icon="inline-start" aria-hidden="true" />Export
	</Dialog.Trigger>
	<Dialog.Content>
		<Dialog.Header>
			<Dialog.Title>Export identities</Dialog.Title>
			<Dialog.Description>
				Download the pictures of every named identity and a manifest with their names in one ZIP.
			</Dialog.Description>
		</Dialog.Header>
		{#if total !== undefined}
			<p role="status" class="text-sm text-muted-foreground">
				{total
					? plural(total, ['# picture selected.', '# pictures selected.'])
					: 'No identities named yet.'}
			</p>
			<Dialog.Footer>
				<Button
					href={resolve('identities/export')}
					download
					data-sveltekit-reload
					disabled={!total}
				>
					<Download data-icon="inline-start" aria-hidden="true" />Download ZIP
				</Button>
			</Dialog.Footer>
		{/if}
	</Dialog.Content>
</Dialog.Root>
