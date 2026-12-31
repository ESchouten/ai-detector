<script lang="ts">
	import * as Alert from '#lib/components/ui/alert/index.ts';
	let { title, message }: { title: string; message?: string } = $props();
</script>

{#if message}
	<Alert.Root variant="destructive">
		<Alert.Title>{title}</Alert.Title>
		<Alert.Description>{message}</Alert.Description>
	</Alert.Root>
{/if}
