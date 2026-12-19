package com.mcagi.bridge.mixin;

import com.mcagi.bridge.McAgiBridgeMod;
import net.minecraft.client.Minecraft;
import net.minecraft.client.MouseHandler;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(MouseHandler.class)
public class MouseHandlerMixin {
    @Shadow
    @Final
    private Minecraft minecraft;

    @Shadow
    private double accumulatedDX;

    @Shadow
    private double accumulatedDY;

    @Inject(method = "turnPlayer", at = @At("HEAD"))
    private void mcagi$injectVirtualMouseDelta(double movementTime, CallbackInfo ci) {
        // Exact inverse of MC MouseHandler.turnPlayer + Entity.turn so 1 deg == 1 deg in-game
        // regardless of mouseSensitivity or invertYMouse (at sens=0.5, sensScale == 1.0 -> / 0.15).
        double dxDeg = McAgiBridgeMod.hid().consumeDx();
        double dyDeg = McAgiBridgeMod.hid().consumeDy();
        if (dxDeg != 0.0 || dyDeg != 0.0) {
            double sens = this.minecraft.options.sensitivity().get() * 0.6 + 0.2;
            double sensScale = sens * sens * sens * 8.0;
            double degToAccum = 1.0 / (0.15 * Math.max(1e-6, sensScale));
            double invertY = this.minecraft.options.invertYMouse().get() ? -1.0 : 1.0;
            this.accumulatedDX += dxDeg * degToAccum;
            this.accumulatedDY += dyDeg * degToAccum * invertY;
        }
    }
}
