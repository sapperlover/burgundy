<?php
/**
 *------
 * BGA framework: © Gregory Isabelli <gisabelli@boardgamearena.com> & Emmanuel Colin <ecolin@boardgamearena.com>
 * CastlesOfBurgundy implementation by fafa (with a little help from Nick Baker) - in public domain (all rights abandoned)
 *
 * This code has been produced on the BGA studio platform for use on http://boardgamearena.com.
 * See http://en.boardgamearena.com/#!doc/Studio for more information.
 * -----
 * 
 * states.inc.php
 * CastlesOfBurgundy game states description
 *
 */

//    !! It is not a good idea to modify this file when a game is running !!

// define constants for state ids
if (!defined('STATE_GAME_END')) { // ensure this block is only invoked once, since it is included multiple times
   define("STATE_SETUP_VARIANT", 2);
   define("STATE_SETUP_CHOICES", 4);
   define("STATE_NEW_PHASE", 10);
   define("STATE_NEW_ROUND", 15);
   define("STATE_PLAYER_ACTION", 20);
   define("STATE_ADV_PLACE_TILE", 24);
   define("STATE_CHOOSE_DEPOT", 28);
   define("STATE_CHOOSE_GOODS", 30);
   define("STATE_ADV_TAKE_TILE", 32);
   define("STATE_ADV_SELL_GOODS", 34);
   define("STATE_CASTLE_ADV_ACTION", 36);
   define("STATE_NEXT_ACTION", 60);
   define("STATE_CONFIRM_TURN", 62);
   define("STATE_NEXT_TURN", 64);
   define("STATE_FINAL_SCORING", 90);
   define("STATE_GAME_END", 99);
}

$machinestates = array(
    STATE_SETUP_VARIANT => array(
        "name" => "setupVariant",
        "description" => "",
        "type" => "game",
        "action" => "stSetupVariant",
        "transitions" => array( "noChoice" => STATE_NEW_PHASE, "setupChoices" => STATE_SETUP_CHOICES, "testState" => 3 )
    ),

    STATE_SETUP_CHOICES => array(
        "name" => "setupChoices",
        "description" => clienttranslate('Some players must make a choice'),
        "descriptionmyturn" => clienttranslate('You must choose a side of this board to play on'), // !! When modifying this, we must also modify the line below! (not very elegant, indeed)
        "descriptionmyturnBoard" => clienttranslate('You must choose a side of this board to play on'), // Same string because it is used in .js to revert to original string when players change their mind after having chosen their board
        "descriptionmyturnCastle" => clienttranslate('You must choose where to place your starting castle'),
        "type" => "multipleactiveplayer",
        "action" => "stSetupChoices",
        "possibleactions" => array( "chooseBoard", "chooseStartingCastle","undoSetupChoices" ),
        "transitions" => array( "castleChosen" => STATE_NEW_PHASE )
    ),

    STATE_NEW_PHASE => array(
        "name" => "newPhase",
        "description" => "",
        "type" => "game",
        "action" => "stNewPhase",
        "transitions" => array( "" => STATE_NEW_ROUND )
    ),

    STATE_NEW_ROUND => array(
        "name" => "newRound",
        "description" => "",
        "type" => "game",
        "updateGameProgression" => true,
        "action" => "stNewRound",
        "transitions" => array( "" => STATE_PLAYER_ACTION )
    ),

    STATE_PLAYER_ACTION => array(
        "name" => "playerAction",
        "description" => clienttranslate('${actplayer} is playing their turn'),
        "descriptionmyturn" => clienttranslate('You may choose a die to perform an action, or buy a tile'), // !! When modifying this, we must also modify the line below! (not very elegant, indeed)
        "descriptionmyturnDefault" => clienttranslate('You may choose a die to perform an action, or buy a tile'),
        // Same string because it is used in .js to revert to original string when a die is unselected
        "descriptionmyturnWithoutBuy" => clienttranslate('You must choose a die to perform an action'),
        "descriptionmyturnDieChosen" => clienttranslate('You must perform an action'),
        "type" => "activeplayer",
        "args" => "argPlayerAction",
        "possibleactions" => array( "undoTurn", "takeTile", "buyTile", "placeTile", "sellGoods", "takeWorkers" ),
        "transitions" => array( "undoTurn" => STATE_PLAYER_ACTION, "nextAction" => STATE_NEXT_ACTION, "townHallPlaced" => STATE_ADV_PLACE_TILE, "shipPlaced" => STATE_CHOOSE_DEPOT, "advTakeTile" => STATE_ADV_TAKE_TILE, "advSellGoods" => STATE_ADV_SELL_GOODS, "castleAdvAction" => STATE_CASTLE_ADV_ACTION, "zombiePass" => STATE_NEXT_TURN )
    ),

    STATE_ADV_PLACE_TILE => array(
        // This state is only used when using the City/Town Hall advantage (code in onTakeFromMainBoard() relies on this)
        "name" => "advPlaceTile",
        "description" => clienttranslate('${actplayer} is playing their turn'),
        "descriptionmyturn" => clienttranslate('Town Hall advantage: you may choose a tile in your storage and place it, or '), // !! When modifying this, we must also modify the line below! (not very elegant, indeed)
        "descriptionmyturnDefault" => clienttranslate('Town Hall advantage: you may choose a tile in your storage and place it, or '),
        // Same string because it is used in .js to revert to original string when a tile is
        // bought during an advPlaceTile state.
        "descriptionmyturnWithBuy" => clienttranslate('Town Hall advantage: you may choose a tile and place it (you may buy a tile beforehand)'),
        "type" => "activeplayer",
        "args" => "argAdvPlaceTile",
        "possibleactions" => array( "undoTurn", "placeTile", "buyTile", "endAction" ),
        "transitions" => array( "undoTurn" => STATE_PLAYER_ACTION, "nextAction" => STATE_NEXT_ACTION, "townHallPlaced" => STATE_ADV_PLACE_TILE, "shipPlaced" => STATE_CHOOSE_DEPOT, "advTakeTile" => STATE_ADV_TAKE_TILE, "advSellGoods" => STATE_ADV_SELL_GOODS, "castleAdvAction" => STATE_CASTLE_ADV_ACTION )
    ),

    STATE_CHOOSE_DEPOT => array(
        "name" => "chooseDepot",
        "description" => clienttranslate('${actplayer} is playing their turn'),
        "descriptionmyturn" => clienttranslate('You must choose a depot to take goods from'),
        "type" => "activeplayer",
        "args" => "argChooseDepot",
        "possibleactions" => array( "undoTurn", "chooseDepot" ),
        "transitions" => array( "undoTurn" => STATE_PLAYER_ACTION, "chooseGoods" => STATE_CHOOSE_GOODS, "nextAction" => STATE_NEXT_ACTION )
    ),

    STATE_CHOOSE_GOODS => array(
        "name" => "chooseGoods",
        "description" => clienttranslate('${actplayer} is playing their turn'),
        "descriptionmyturn" => clienttranslate('You must choose ${nbToSelect} goods type(s) to take'),
        "type" => "activeplayer",
        "args" => "argChooseGoods",
        "possibleactions" => array( "undoTurn", "chooseGoods" ),
        "transitions" => array( "undoTurn" => STATE_PLAYER_ACTION, "nextAction" => STATE_NEXT_ACTION )
    ),

    STATE_ADV_TAKE_TILE => array(
        // This state is only used when using the Carpenter, Church or Market advantage
        "name" => "advTakeTile",
        "description" => clienttranslate('${actplayer} is playing their turn'),
        "descriptionmyturn" => clienttranslate('Advantage: you may take a six-sided tile from the main board without a die, or '),
        "type" => "activeplayer",
        "args" => "argAdvTakeTile",
        "possibleactions" => array( "undoTurn", "takeTile", "endAction" ),
        "transitions" => array( "undoTurn" => STATE_PLAYER_ACTION, "nextAction" => STATE_NEXT_ACTION )
    ),

    STATE_ADV_SELL_GOODS => array(
        // This state is only used when using the Warehouse advantage
        "name" => "advSellGoods",
        "description" => clienttranslate('${actplayer} is playing their turn'),
        "descriptionmyturn" => clienttranslate('Warehouse advantage: you may choose a goods type to sell, or '),
        "type" => "activeplayer",
        "possibleactions" => array( "undoTurn", "sellGoods", "endAction" ),
        "transitions" => array( "undoTurn" => STATE_PLAYER_ACTION, "nextAction" => STATE_NEXT_ACTION )
    ),

    STATE_CASTLE_ADV_ACTION => array(
        // This state is only used when using the Castle or Pleasure garden advantage
        "name" => "castleAdvAction",
        "description" => clienttranslate('${actplayer} is playing their turn'),
        "descriptionmyturn" => clienttranslate('Castle advantage: you must take a tile, place a tile, sell goods, or take workers'), // !! When modifying this, we must also modify the line below! (not very elegant, indeed)
        "descriptionmyturnDefault" => clienttranslate('Castle advantage: you must take a tile, place a tile, sell goods, or take workers'),
        // Same string because it is used in .js to revert to original string when a tile is
        // bought during a castleAdvAction state.
        "descriptionmyturnWithBuy" => clienttranslate('Castle advantage: you must take a tile, place a tile, sell goods, or take workers (you may buy a tile beforehand)'),
        "type" => "activeplayer",
        "args" => "argCastleAdvAction",
        "possibleactions" => array( "undoTurn", "takeTile", "buyTile", "placeTile", "sellGoods", "takeWorkers" ),
        "transitions" => array( "undoTurn" => STATE_PLAYER_ACTION, "nextAction" => STATE_NEXT_ACTION,
            "townHallPlaced" => STATE_ADV_PLACE_TILE, "shipPlaced" => STATE_CHOOSE_DEPOT, "advTakeTile" => STATE_ADV_TAKE_TILE,
            "advSellGoods" => STATE_ADV_SELL_GOODS, "castleAdvAction" => STATE_CASTLE_ADV_ACTION )
    ),

    // Expansion 2: parkAdvAction

    STATE_NEXT_ACTION => array(
        "name" => "nextAction",
        "description" => "",
        "type" => "game",
        "action" => "stNextAction",
        "transitions" => array( "nextAction" => STATE_PLAYER_ACTION, "askConfirmTurn" => STATE_CONFIRM_TURN )
    ),

    STATE_CONFIRM_TURN => array(
        "name" => "confirmTurn",
        "description" => clienttranslate('${actplayer} is playing their turn'),
        "descriptionmyturn" => clienttranslate('Confirm turn? (buying a tile is still possible)'),
        "descriptionmyturnWithoutBuy" => clienttranslate('Confirm turn?'),
        "type" => "activeplayer",
        "args" => "argConfirmTurn",
        "possibleactions" => array( "buyTile", "undoTurn", "turnConfirmed" ),
        "transitions" => array( "undoTurn" => STATE_PLAYER_ACTION, "nextAction" => STATE_NEXT_ACTION, "nextTurn" => STATE_NEXT_TURN )
    ),

    STATE_NEXT_TURN => array(
        "name" => "nextTurn",
        "description" => "",
        "type" => "game",
        "action" => "stNextTurn",
        "transitions" => array( "nextAction" => STATE_PLAYER_ACTION, "nextRound" => STATE_NEW_ROUND, "nextPhase" => STATE_NEW_PHASE, "finalScoring" => STATE_FINAL_SCORING )
    ),

    STATE_FINAL_SCORING => array(
        "name" => "finalScoring",
        "description" => "",
        "type" => "game",
        "action" => "stFinalScoring",
        "transitions" => array( "" => STATE_GAME_END )
    ),
);



