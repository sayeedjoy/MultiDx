/**
 * Test case generator for the ovarian cancer (Q-SEAL) prediction form.
 *
 * The model takes encoded bin indices: 0-2 for every feature except MCH (0-3).
 * CA125, HE4 and Age drive the prediction most. With these rules, checked
 * against the model, positive cases score malignant and negative cases benign.
 */

import type { FormValues } from "@/components/prediction-components"

/**
 * Generate a random integer between min and max (inclusive)
 */
function randomInt(min: number, max: number): number {
    return Math.floor(Math.random() * (max - min + 1)) + min
}

/** Bins for the features that the case type does not fix. */
function randomBackground(): FormValues {
    return {
        ag: String(randomInt(0, 2)),
        age: String(randomInt(0, 2)),
        alb: String(randomInt(0, 2)),
        alp: String(randomInt(0, 2)),
        ast: String(randomInt(0, 2)),
        baso_pct: String(randomInt(0, 2)),
        ca125: String(randomInt(0, 2)),
        glo: String(randomInt(0, 2)),
        he4: String(randomInt(0, 2)),
        lym_abs: String(randomInt(0, 2)),
        mch: String(randomInt(0, 3)),
        plt: String(randomInt(0, 2))
    }
}

/**
 * Generate a negative (benign) test case: low CA125 and HE4, younger, higher albumin.
 */
export function generateNegativeTestCase(): FormValues {
    return {
        ...randomBackground(),
        ca125: "0",
        he4: "0",
        age: String(randomInt(0, 1)),
        alb: String(randomInt(1, 2))
    }
}

/**
 * Generate a positive (malignant) test case: high CA125 and HE4, older, lower albumin.
 */
export function generatePositiveTestCase(): FormValues {
    return {
        ...randomBackground(),
        ca125: "2",
        he4: "2",
        age: String(randomInt(1, 2)),
        alb: String(randomInt(0, 1))
    }
}
