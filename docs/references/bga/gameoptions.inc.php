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
 * gameoptions.inc.php
 *
 * CastlesOfBurgundy game options description
 * 
 * In this file, you can define your game options (= game variants).
 *   
 * Note: If your game has no variant, you don't have to modify this file.
 *
 * Note²: All options defined in this file should have a corresponding "game state labels"
 *        with the same ID (see "initGameStateLabels" in castlesofburgundy.game.php)
 *
 * !! It is not a good idea to modify this file when a game is running !!
 *
 */

$game_options = array(
    100 => array(
        "name" => totranslate("Setup (player boards)"),
        "values" => array(
            1 => array( "name" => totranslate("Classical setup (choose one board from two)"),
                        "tmdisplay" => totranslate("Classical setup (choose one board from two)"),
                        "description" => totranslate("Each player is given a two-sided player board, chooses one side, and chooses the place of their starting castle"),
                      ),
            2 => array( "name" => totranslate("Beginner setup (board 1 or 2, random)"),
                        "tmdisplay" => totranslate("Beginner setup"),
                        "description" => totranslate("Each player is given one of the two beginner boards (the same for every player), and the starting castle is placed in the center space"),
                      ),
            3 => array( "name" => totranslate("One random board per player (no choice)"),
                        "tmdisplay" => totranslate("One random board per player (no choice)"),
                        "description" => totranslate("Each player is given a single random board, and chooses the place of their starting castle"),
                      ),
            4 => array( "name" => totranslate("Random board without board 8"),
                        "tmdisplay" => totranslate("Random board without board 8"),
                        "description" => totranslate("Each player is given a single random board (board #8 is not included, because it is unbalanced), and chooses the place of their starting castle"),
                      ),
            5 => array( "name" => totranslate("Identical (random) board for all players"),
                        "tmdisplay" => totranslate("Identical (random) board for all players"),
                        "description" => totranslate("All players are given the same board (chosen randomly), and choose the place of their starting castle"),
                      ),
            6 => array( "name" => totranslate("Beginner setup (board 1)"), 
                        "tmdisplay" => totranslate("Beginner setup (board 1)"),
                        "description" => totranslate("Each player is given a beginner board (#1), and the starting castle is placed in the center space"),
                      ),
            7 => array( "name" => totranslate("Beginner setup (board 2)"), 
                        "tmdisplay" => totranslate("Beginner setup (board 2)"),
                        "description" => totranslate("Each player is given a beginner board (#2), and the starting castle is placed in the center space"),
                      ),
        ),
        "default" => 4,
    ),

    101 => array(
        "name" => totranslate("Edition"),
        "values" => array(
            1 => array( "name" => totranslate("First edition"), "tmdisplay" => totranslate("First edition") ),
            2 => array( "name" => totranslate("2019 edition"), "tmdisplay" => totranslate("2019 edition") ),
        ),
        "default" => 2,
    ),

    102 => array(
        "name" => totranslate("See only confirmed moves"),
        "values" => array(
            1 => array( "name" => totranslate("Yes"),
                        "tmdisplay" => totranslate("See only confirmed moves"),
                        "description" => totranslate(""),
                      ),
            2 => array( "name" => totranslate("No"),
                        "tmdisplay" => totranslate("See all opponent's moves in real-time"),
                        "description" => totranslate(""),
                      ),
        ),
        "default" => 1,
    ),

    /* Example of game variant:
    // note: game variant ID should start at 100 (ie: 100, 101, 102, ...). The maximum is 199.
    100 => array(
                'name' => totranslate('my game option'),    
                'values' => array(

                            // A simple value for this option:
                            1 => array( 'name' => totranslate('option 1') )

                            // A simple value for this option.
                            // If this value is chosen, the value of "tmdisplay" is displayed in the game lobby
                            2 => array( 'name' => totranslate('option 2'), 'tmdisplay' => totranslate('option 2') ),

                            // Another value, with other options:
                            //  beta=true => this option is in beta version right now.
                            //  nobeginner=true  =>  this option is not recommended for beginners
                            3 => array( 'name' => totranslate('option 3'),  'beta' => true, 'nobeginner' => true ),) )
                        )
            )

    */
);

  //////    W A R N I N G   ! ! !  These strings are duplicated in castlesofburgundy_data.js,
  //////                           because strings in gameoptions.inc.php are not available in
  //////                           clients (clienttranslate() is not possible in this file). So when
  //////                           modifying one of these files, we must also modify the other one!
$game_preferences = [
    100 => [
        'name' => totranslate('Possible moves display'),
        'needReload' => false,
        'values' => [
            1 => [ 'name' => totranslate( 'Always display all possible moves' ), 'cssPref' => 'possMoves_all' ],
            2 => [ 'name' => totranslate( 'Display non obvious possible moves' ), 'cssPref' => 'possMoves_nonObvious' ],
            3 => [ 'name' => totranslate( 'Display almost nothing' ), 'cssPref' => 'possMoves_nothing' ],
        ],
        'default' => 2,
    ],
    101 => [
        'name' => totranslate('Zoom level'),
        'needReload' => false,
        'values' => [
            6 => [ 'name' => '6' ],
            7 => [ 'name' => '7' ],
            8 => [ 'name' => '8' ],
            9 => [ 'name' => '9' ],
            10 => [ 'name' => '10' ],
            11 => [ 'name' => '11' ],
            12 => [ 'name' => '12' ],
            13 => [ 'name' => '13' ],
            14 => [ 'name' => '14' ],
            15 => [ 'name' => '15' ],
            16 => [ 'name' => '16' ],
            17 => [ 'name' => '17' ],
            18 => [ 'name' => '18' ],
            19 => [ 'name' => '19' ],
            20 => [ 'name' => '20' ],
        ],
        'default' => 12,
    ],
    102 => [
        'name' => totranslate('Workers needed'),
        'needReload' => false,
        'values' => [
            1 => [ 'name' => totranslate( "Display workers needed" ), 'cssPref' => 'possMovesWithWorkers_yes' ],
            2 => [ 'name' => totranslate( "Don't display workers needed" ) ],
        ],
        'default' => 2,
    ],
    103 => [
        'name' => totranslate('Estate / duchy background'),
        'needReload' => false,
        'values' => [
            1 => [ 'name' => totranslate( 'Normal background' ) ],
            2 => [ 'name' => totranslate( 'Lighter background' ), 'cssPref' => 'lightEstBg' ],
        ],
        'default' => 1,
    ],
    104 => [
        'name' => totranslate('Tiles art'),
        'needReload' => true, // Needed to ensure image loading and spritePos adjusting for yellow tiles 6, 15 and 26
        'values' => [
            1 => [ 'name' => totranslate( 'Use art from the edition chosen in the table settings' ) ],
            2 => [ 'name' => totranslate( 'Always use first edition art' ), 'cssPref' => 'cob_1stEd' ],
            3 => [ 'name' => totranslate( 'Always use 2019 edition art' ), 'cssPref' => 'cob_2019Ed' ],
        ],
        'default' => 1,
    ],
    
];
